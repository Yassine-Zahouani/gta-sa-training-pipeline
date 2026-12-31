// Engine speed fixes for GTA San Andreas 1.0 US, loaded as scripts/projai_perf.asi.
// They change how long the game's own code takes, never what it draws. Found by sampling
// the main thread during AI drives (2026-12-22, ~21 ms a frame):
//
//  1 BEAT   With the frame limiter off, the main loop asks on every frame whether the radio
//           song has beat data; the engine opens the song file and reads 8 KB each time
//           (3.2% of the main thread, plus the virus scanner). The answer is kept per song.
//  2 AUDIO  The sound engine was written for 25-30 frames a second and cost 15% of the main
//           thread at 50-60. It now runs at most every AUDIO_MIN_MS, so 30 times a second at
//           60 fps.
//  4 EDGES  Shadow outlines look for every edge in a list, entry by entry (2.7%). Same
//           search, same result, eight entries at a time.
//  8 SHOW   The engine waits for a screen refresh with every frame it shows, so a frame that
//           needs 17 ms instead of 16.7 takes 33. In a window Windows composes the picture and
//           nothing can tear, so that wait is switched off with the engine's own code and
//           replaced by an even pace at the screen's rate, in which a frame that is a little
//           late is made up for by the next ones.
//
// <game dir>/gtasa_perf.txt may hold the sum of the fixes to use (15 = all, 0 = none); it is
// looked at twice a second, so they can be compared while driving. Delete the .asi to remove
// everything; gta_sa.exe is not modified on disk. A spot another mod has changed is left alone.
#include <windows.h>
#include <dwmapi.h>
#include <emmintrin.h>
#include <stdio.h>
#include <string.h>

enum { FIX_BEAT = 1, FIX_AUDIO = 2, FIX_EDGES = 4, FIX_SHOW = 8, FIX_ALL = 15 };
#define AUDIO_MIN_MS 20.0
#define BEAT_BYTES 0x1F84
#define BEAT_KEEP_MS 10000      // read again now and then, in case one read failed

struct PerfStats {              // shared memory "GTASA_Perf_Stats", for the frame-rate tools
    LONG installed, flags;      // sums of FIX_*
    LONG audioRuns, audioSkips;
    LONG beatReads, beatKept;
    LONG showSwitches, showLate; // device resets for fix 8; frames shown behind the pace
    LONGLONG audioUs, beatUs;
};
static PerfStats g_local;
static PerfStats* g_stats = &g_local;
static volatile LONG g_flags = FIX_ALL;

static LONGLONG MicroSeconds() {
    static LARGE_INTEGER freq = {};
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (LONGLONG)(t.QuadPart * 1000000.0 / freq.QuadPart);
}

// --- 1: the song's beat data ------------------------------------------------------------
typedef void* (__fastcall* BeatLoad_t)(void* loader, void*, DWORD track);
typedef void* (__cdecl* GameNew_t)(size_t);
static BeatLoad_t g_beatLoad = (BeatLoad_t)0x4E0A70;
static GameNew_t g_gameNew = (GameNew_t)0x82119A;     // the caller frees with the game's delete

static void* __fastcall BeatLoadKept(void* loader, void*, DWORD track) {
    static BYTE kept[BEAT_BYTES];
    static DWORD keptTrack = 0xFFFFFFFF, keptAt = 0;
    static void* keptLoader = NULL;
    LONGLONG t0 = MicroSeconds();
    DWORD now = GetTickCount();
    void* data = NULL;
    if ((g_flags & FIX_BEAT) && track == keptTrack && loader == keptLoader && now - keptAt < BEAT_KEEP_MS
            && (data = g_gameNew(BEAT_BYTES)) != NULL) {
        memcpy(data, kept, BEAT_BYTES);
        g_stats->beatKept++;
    } else {
        data = g_beatLoad(loader, NULL, track);
        if (data) { memcpy(kept, data, BEAT_BYTES); keptTrack = track; keptLoader = loader; keptAt = now; }
        g_stats->beatReads++;
    }
    g_stats->beatUs += MicroSeconds() - t0;
    return data;
}

// --- 2: the sound engine's rate -----------------------------------------------------------
typedef void (__fastcall* AudioService_t)(void* engine, void*);
static AudioService_t g_audioService = (AudioService_t)0x507750;

static void __fastcall AudioServicePaced(void* engine, void*) {
    static LONGLONG last = 0;
    LONGLONG t0 = MicroSeconds();
    if ((g_flags & FIX_AUDIO) && t0 - last < (LONGLONG)(AUDIO_MIN_MS * 1000)) { g_stats->audioSkips++; return; }
    last = t0;
    g_audioService(engine, NULL);
    g_stats->audioRuns++;
    g_stats->audioUs += MicroSeconds() - t0;
}

// --- 4: edges of a shadow outline ---------------------------------------------------------
// The list holds pairs of 16-bit corner numbers. An edge met a second time, in either
// direction, is inside the outline: the last entry takes its place. Otherwise it is added.
static void __cdecl AddEdgeFast(DWORD* edges, WORD* count, DWORD a, DWORD b) {
    int n = *count, i = 0;
    DWORD ab = (a & 0xFFFF) | (b << 16), ba = (b & 0xFFFF) | (a << 16);
    __m128i x = _mm_set1_epi32((int)ab), y = _mm_set1_epi32((int)ba);
    for (; i + 8 <= n; i += 8) {
        __m128i p = _mm_loadu_si128((const __m128i*)(edges + i)), q = _mm_loadu_si128((const __m128i*)(edges + i + 4));
        __m128i hp = _mm_or_si128(_mm_cmpeq_epi32(p, x), _mm_cmpeq_epi32(p, y));
        __m128i hq = _mm_or_si128(_mm_cmpeq_epi32(q, x), _mm_cmpeq_epi32(q, y));
        if (_mm_movemask_epi8(_mm_or_si128(hp, hq))) break;       // the exact entry is found below
    }
    for (; i < n; ++i)
        if (edges[i] == ab || edges[i] == ba) {
            if (n > 1) edges[i] = edges[n - 1];
            *count = (WORD)(n - 1);
            return;
        }
    edges[n] = ab;
    *count = (WORD)(n + 1);
}

// The engine's own calling convention: ecx = list, edx = &count, di = a, stack = b, and its
// callers count on ecx and edx surviving. With the fix off, the replaced bytes run as before.
static DWORD g_edgeResume = 0x70FA75;
static __declspec(naked) void AddEdgeHook() {
    __asm {
        test g_flags, 4
        jnz fast
        push ebx
        movzx ebx, word ptr [edx]
        push ebp
        jmp dword ptr [g_edgeResume]
    fast:
        push ecx
        push edx
        mov eax, [esp + 12]
        push eax
        push edi
        push edx
        push ecx
        call AddEdgeFast
        add esp, 16
        pop edx
        pop ecx
        ret
    }
}

// --- 8: showing a frame -------------------------------------------------------------------
// RwCameraShowRaster(camera, window, flags). Its driver half (0x7F99B0) compares flag 1 (wait
// for the refresh) with the device's setting and, when they differ, resets the device itself:
// no flag and setting ONE -> IMMEDIATE, flag and setting IMMEDIATE -> ONE.
typedef void* (__cdecl* ShowRaster_t)(void* camera, void* window, DWORD flags);
static ShowRaster_t g_showRaster = (ShowRaster_t)0x7EE370;
static DWORD* g_interval = (DWORD*)0xC9C074;            // D3DPRESENT_PARAMETERS at 0xC9C040
static const DWORD* g_windowed = (const DWORD*)0xC9C060;
static const DWORD* g_player = (const DWORD*)0xB6F5F0;       // no device reset before the game itself runs
#define SHOW_WAIT 1u
#define SHOW_IMMEDIATE 0x80000000u
#define SHOW_MAX_REFUSED 3

// When the next frame may start, in microseconds. A late frame keeps its place in the beat, so
// the next ones catch up; more than one beat behind is given up instead of rushed.
struct Pacer {
    LONGLONG due;
    LONGLONG Next(LONGLONG now, LONGLONG beat) {
        due += beat;
        if (now - due > 5 * beat || due - now > 2 * beat) due = now;       // first frame, loading, menu
        else if (now - due > beat) due = now - beat;
        return due;
    }
    // Drifts the beat towards half-way between two refreshes, at most 1/50 beat a frame: a
    // frame then has the same room on both sides before it lands in another refresh.
    void Align(LONGLONG refresh, LONGLONG beat) {
        LONGLONG off = (due - refresh - beat / 2) % beat, step = beat / 50;
        if (off < 0) off += beat;
        if (off > beat / 2) off -= beat;
        due -= off > step ? step : off < -step ? -step : off;
    }
};

static void WaitUntil(LONGLONG at) {
    static HANDLE timer = CreateWaitableTimerExW(NULL, NULL, 2 /* high resolution */, TIMER_ALL_ACCESS);
    for (LONGLONG left; (left = at - MicroSeconds()) > 100;) {
        LARGE_INTEGER t;
        t.QuadPart = -left * 10;
        if (timer && SetWaitableTimer(timer, &t, 0, NULL, NULL, FALSE)) WaitForSingleObject(timer, 100);
        else Sleep(1);
    }
}

// The screen's beat and one refresh time from Windows' composer, looked up twice a second.
static bool ScreenBeat(LONGLONG now, LONGLONG* beat, LONGLONG* refresh) {
    static LONGLONG asked = 0, s_beat = 16667, s_refresh = 0;
    if (!asked || now - asked > 500000) {
        LARGE_INTEGER f;
        DWM_TIMING_INFO info = {};
        info.cbSize = sizeof info;
        asked = now;
        QueryPerformanceFrequency(&f);
        s_refresh = 0;
        if (SUCCEEDED(DwmGetCompositionTimingInfo(NULL, &info)) && info.qpcRefreshPeriod) {
            double us = info.qpcRefreshPeriod * 1000000.0 / f.QuadPart;
            int every = (int)(16667.0 / us + 0.5);           // 120 Hz: every second refresh
            if (us > 4000 && us < 25000) {
                s_beat = (LONGLONG)(us * (every < 1 ? 1 : every) + 0.5);
                s_refresh = (LONGLONG)(info.qpcVBlank * 1000000.0 / f.QuadPart);
            }
        }
    }
    *beat = s_beat;
    *refresh = s_refresh;
    return s_refresh != 0;
}

static void* __cdecl ShowPaced(void* camera, void* window, DWORD flags) {
    static Pacer pacer = {};
    static int refused = 0;
    static bool ours = false;
    static DWORD before = 0;                // the setting we found
    bool want = (g_flags & FIX_SHOW) && *g_windowed && refused < SHOW_MAX_REFUSED;
    if (!want) {
        if (!ours || *g_interval != SHOW_IMMEDIATE) { ours = false; return g_showRaster(camera, window, flags); }
        void* back = g_showRaster(camera, window, flags | SHOW_WAIT);
        *g_interval = before;               // left at ONE, the next frame without the flag would undo it
        g_stats->showSwitches++;
        ours = false;
        return back;
    }
    bool change = *g_interval != SHOW_IMMEDIATE;
    if (change && !*g_player) return g_showRaster(camera, window, flags);
    if (change) { before = *g_interval; *g_interval = SHOW_WAIT; g_stats->showSwitches++; }
    void* shown = g_showRaster(camera, window, flags & ~SHOW_WAIT);
    if (change && *g_interval != SHOW_IMMEDIATE) { ++refused; return shown; }    // something else insists
    if (change) ours = true;
    LONGLONG now = MicroSeconds(), beat, refresh;
    bool known = ScreenBeat(now, &beat, &refresh);
    LONGLONG due = pacer.Next(now, beat);
    if (due > now) {
        if (known) pacer.Align(refresh, beat);
        WaitUntil(pacer.due);
    } else g_stats->showLate++;
    return shown;
}

// --- installing -----------------------------------------------------------------------------
static bool Patch(DWORD at, BYTE op, const void* target, const BYTE expected[5]) {
    BYTE* p = (BYTE*)at;
    DWORD old;
    if (memcmp(p, expected, 5) != 0) return false;
    if (!VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &old)) return false;
    p[0] = op;
    *(DWORD*)(p + 1) = (DWORD)target - (at + 5);
    VirtualProtect(p, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), p, 5);
    return true;
}

static DWORD WINAPI WatchSettings(LPVOID) {
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(PerfStats), "Local\\GTASA_Perf_Stats");
    PerfStats* shared = map ? (PerfStats*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(PerfStats)) : NULL;
    if (shared) { *shared = g_local; g_stats = shared; }
    char path[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, path, MAX_PATH);
    char* slash = (n > 0 && n < MAX_PATH) ? strrchr(path, '\\') : NULL;
    if (!slash) return 0;
    strcpy_s(slash + 1, MAX_PATH - (slash + 1 - path), "gtasa_perf.txt");
    FILETIME seen = {};
    for (;; Sleep(500)) {
        WIN32_FILE_ATTRIBUTE_DATA a;
        if (!GetFileAttributesExA(path, GetFileExInfoStandard, &a)) { g_flags = FIX_ALL; seen.dwLowDateTime = seen.dwHighDateTime = 0; }
        else if (CompareFileTime(&a.ftLastWriteTime, &seen) != 0) {
            FILE* f = NULL;
            int v;
            if (fopen_s(&f, path, "r") == 0 && f) {
                if (fscanf_s(f, "%d", &v) == 1) { g_flags = v & FIX_ALL; seen = a.ftLastWriteTime; }
                fclose(f);
            }
        }
        g_stats->flags = g_flags;
    }
}

#ifndef PERF_TEST
BOOL WINAPI DllMain(HINSTANCE dll, DWORD reason, LPVOID) {
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    DisableThreadLibraryCalls(dll);
    // Only GTA SA 1.0 US has these bytes here; anything else is left as it is.
    static const BYTE beat[5] = { 0xE8, 0x85, 0x7A, 0x00, 0x00 };      // call 004E0A70
    static const BYTE audio[5] = { 0xE8, 0xC0, 0x8D, 0xFC, 0xFF };     // call 00507750
    static const BYTE edges[5] = { 0x53, 0x0F, 0xB7, 0x1A, 0x55 };     // push ebx; movzx ebx,[edx]; push ebp
    static const BYTE show[5] = { 0xE8, 0x06, 0x91, 0x0A, 0x00 };      // call 007EE370
    if ((DWORD)GetModuleHandleA(NULL) != 0x400000) return TRUE;
    if (Patch(0x4D8FE6, 0xE8, (const void*)BeatLoadKept, beat)) g_local.installed |= FIX_BEAT;
    if (Patch(0x53E98B, 0xE8, (const void*)AudioServicePaced, audio)) g_local.installed |= FIX_AUDIO;
    if (Patch(0x70FA70, 0xE9, (const void*)AddEdgeHook, edges)) g_local.installed |= FIX_EDGES;
    if (Patch(0x745265, 0xE8, (const void*)ShowPaced, show)) g_local.installed |= FIX_SHOW;
    CreateThread(NULL, 0, WatchSettings, NULL, 0, NULL);
    return TRUE;
}
#endif
