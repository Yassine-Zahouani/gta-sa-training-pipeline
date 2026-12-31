#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <string.h>

#pragma comment(lib, "d3d9.lib")
#pragma comment(lib, "user32.lib")

#define TARGET_W 84
#define TARGET_H 84
#define PIXEL_COUNT (TARGET_W * TARGET_H)

// Colour feed for seeing traffic lights (2026-11-24). The 84x84 grey feed below is
// unchanged; this second block carries RGB at RGB_W x RGB_H plus a wall-clock
// timestamp (Unix ms, the clock the perception script stamps its frames with) so
// each image can be paired with the game's own light phase as a training label.
#define RGB_W 320
#define RGB_H 320
#define RGB_BYTES (RGB_W * RGB_H * 3)

// Road feed for the lane detector (2026-11-29): the lower part of the screen (the
// road ahead of the car) in colour, ROAD_W x ROAD_H, same header as the light feed.
// Crop from <game dir>\gtasa_camera_road_crop.txt ("left top right bottom" fractions).
#define ROAD_W 160
#define ROAD_H 96
#define ROAD_BYTES (ROAD_W * ROAD_H * 3)

// The offline test (native_camera/test_capture.cpp) builds this file with its own
// device pointer and shared-memory names.
#ifndef GAME_DEVICE_PTR
#define GAME_DEVICE_PTR ((IDirect3DDevice9**)0xC97C28)
#endif
#ifndef SHM_NAME
#define SHM_NAME(x) "Local\\" x
#endif

#pragma pack(push, 1)
struct CameraRoadSHM {
    UINT64 frame_id;
    UINT64 timestamp_ms;
    UINT64 unix_ms;
    UINT32 width;
    UINT32 height;
    UINT32 channels;
    UINT32 commit_seq;
    BYTE pixels[ROAD_BYTES];
};

struct CameraRgbSHM {
    UINT64 frame_id;
    UINT64 timestamp_ms;   // ms since the plugin started (same base as the grey feed)
    UINT64 unix_ms;        // wall clock, Unix epoch milliseconds
    UINT32 width;
    UINT32 height;
    UINT32 channels;       // 3: R, G, B (row-major, top row first)
    UINT32 commit_seq;     // sequence lock: odd = writing in progress, even = committed
    BYTE pixels[RGB_BYTES];
};

struct CameraFrameSHM {
    UINT64 frame_id;
    UINT64 timestamp_ms;
    UINT32 width;
    UINT32 height;
    UINT32 commit_seq; // sequence lock: odd = writing in progress, even = committed
    BYTE pixels[PIXEL_COUNT];
};

// What the capture costs the game, for tools that check the frame rate. Times are
// totals in microseconds spent inside the Present hook since the plugin started.
struct CameraStatsSHM {
    UINT32 mode;          // CAPTURE_* in use
    UINT32 captures;      // pictures published
    UINT32 presents;      // frames shown
    UINT32 gave_up;       // captures dropped because the copy never finished
    UINT64 copy_us;       // StretchRect + asking for the copy
    UINT64 collect_us;    // waiting for and reading the copy
    UINT64 worst_us;      // longest single stay in the hook
    UINT64 wait_frames;   // frames between taking and publishing, summed
    UINT64 pace_us;       // waiting so as not to run ahead of the card
    UINT32 pace;          // frames ahead allowed
    UINT32 reserved;
};
#pragma pack(pop)

static HANDLE g_hMapFile = NULL;
static CameraFrameSHM* g_pSHM = NULL;
static UINT64 g_frameId = 0;
static ULONGLONG g_startTime = 0;

static IDirect3DDevice9* g_pDevice = NULL;
static IDirect3DSurface9* g_pDownscaleRT = NULL;
static IDirect3DSurface9* g_pSysmemSurface = NULL;
static HANDLE g_hRgbMapFile = NULL;
static CameraRgbSHM* g_pRgb = NULL;
static UINT64 g_rgbFrameId = 0;
static IDirect3DSurface9* g_pRgbRT = NULL;
static IDirect3DSurface9* g_pRgbSysmem = NULL;
static HANDLE g_hRoadMapFile = NULL;
static CameraRoadSHM* g_pRoad = NULL;
static UINT64 g_roadFrameId = 0;
static IDirect3DSurface9* g_pRoadRT = NULL;
static IDirect3DSurface9* g_pRoadSysmem = NULL;

static IDirect3DQuery9* g_pCopyDone = NULL;
static IDirect3DQuery9* g_pFrameDone[2] = { NULL, NULL };
static HANDLE g_hStatsMapFile = NULL;
static CameraStatsSHM* g_pStats = NULL;

static UINT64 UnixMs() {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER t;
    t.LowPart = ft.dwLowDateTime;
    t.HighPart = ft.dwHighDateTime;
    return (t.QuadPart - 116444736000000000ULL) / 10000ULL;   // 100 ns since 1601 -> ms since 1970
}

typedef HRESULT (WINAPI* Present_t)(IDirect3DDevice9*, const RECT*, const RECT*, HWND, const RGNDATA*);
typedef HRESULT (WINAPI* Reset_t)(IDirect3DDevice9*, D3DPRESENT_PARAMETERS*);

static Present_t g_origPresent = NULL;
static Reset_t g_origReset = NULL;
typedef HRESULT (WINAPI* BeginScene_t)(IDirect3DDevice9*);
static BeginScene_t g_origBeginScene = NULL;

// How a picture gets from the graphics card to shared memory. The first version read it
// back at once (CAPTURE_WAIT): the game then stood still until the card had finished the
// whole frame, ~11 ms on frames with a capture while driving (28.5 against 17.8 ms,
// 2026-12-22), so ~15 frames a second missed the 60 Hz deadline. The other two ask for
// the copy, go on, and read it on a later frame once a query says it has arrived.
// Asking makes the driver wait for all work the card still has: at the end of a frame that
// is the whole frame, when the next one starts drawing next to nothing. On a nearly full
// card that is 50 against 60 fps, the same as without pictures (test_capture.cpp).
#define CAPTURE_WAIT 0        // copy and read back at once
#define CAPTURE_LATER 1       // ask for the copy on the captured frame, read when done
#define CAPTURE_NEXT_SCENE 2  // ask when the next frame starts drawing, read when done
#define CAPTURE_DEFAULT CAPTURE_NEXT_SCENE
#define COPY_GIVE_UP_FRAMES 30
static int g_mode = CAPTURE_DEFAULT;
// Frames the game may be ahead of the graphics card: 0 = as many as the driver likes (3).
// Waiting for the card used to keep this short as a side effect; a long queue makes the
// time between frames uneven even when every frame is ready in time.
#define PACE_DEFAULT 1
static int g_pace = PACE_DEFAULT;
static UINT32 g_paceFrame = 0;
static bool g_paceIssued[2] = { false, false };
enum { IDLE, TAKEN, ASKED };
static int g_state = IDLE;
static int g_stateFrames = 0;             // frames since the picture was taken
static UINT64 g_takenTick = 0, g_takenUnix = 0;

static void ReleaseSurfaces() {
    g_state = IDLE;
    if (g_pCopyDone) { g_pCopyDone->Release(); g_pCopyDone = NULL; }
    for (int i = 0; i < 2; ++i) {
        if (g_pFrameDone[i]) { g_pFrameDone[i]->Release(); g_pFrameDone[i] = NULL; }
        g_paceIssued[i] = false;
    }
    if (g_pRoadSysmem) { g_pRoadSysmem->Release(); g_pRoadSysmem = NULL; }
    if (g_pRoadRT) { g_pRoadRT->Release(); g_pRoadRT = NULL; }
    if (g_pRgbSysmem) {
        g_pRgbSysmem->Release();
        g_pRgbSysmem = NULL;
    }
    if (g_pRgbRT) {
        g_pRgbRT->Release();
        g_pRgbRT = NULL;
    }
    if (g_pSysmemSurface) {
        g_pSysmemSurface->Release();
        g_pSysmemSurface = NULL;
    }
    if (g_pDownscaleRT) {
        g_pDownscaleRT->Release();
        g_pDownscaleRT = NULL;
    }
}

static HRESULT CreateSurfaces(IDirect3DDevice9* pDev) {
    ReleaseSurfaces();
    HRESULT hr = pDev->CreateRenderTarget(
        TARGET_W, TARGET_H, D3DFMT_X8R8G8B8,
        D3DMULTISAMPLE_NONE, 0, FALSE, &g_pDownscaleRT, NULL
    );
    if (FAILED(hr)) return hr;

    hr = pDev->CreateOffscreenPlainSurface(
        TARGET_W, TARGET_H, D3DFMT_X8R8G8B8,
        D3DPOOL_SYSTEMMEM, &g_pSysmemSurface, NULL
    );
    if (FAILED(hr)) {
        ReleaseSurfaces();
        return hr;
    }
    // Colour surfaces: failure here only disables the colour feed.
    if (FAILED(pDev->CreateRenderTarget(RGB_W, RGB_H, D3DFMT_X8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE,
                                        &g_pRgbRT, NULL))
        || FAILED(pDev->CreateOffscreenPlainSurface(RGB_W, RGB_H, D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM,
                                                    &g_pRgbSysmem, NULL))) {
        if (g_pRgbRT) { g_pRgbRT->Release(); g_pRgbRT = NULL; }
        if (g_pRgbSysmem) { g_pRgbSysmem->Release(); g_pRgbSysmem = NULL; }
    }
    // Without the query (very old drivers) captures fall back to waiting.
    if (FAILED(pDev->CreateQuery(D3DQUERYTYPE_EVENT, &g_pCopyDone))) g_pCopyDone = NULL;
    for (int i = 0; i < 2; ++i)
        if (FAILED(pDev->CreateQuery(D3DQUERYTYPE_EVENT, &g_pFrameDone[i]))) g_pFrameDone[i] = NULL;
    // Road surfaces: failure only disables the road feed.
    if (FAILED(pDev->CreateRenderTarget(ROAD_W, ROAD_H, D3DFMT_X8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE,
                                        &g_pRoadRT, NULL))
        || FAILED(pDev->CreateOffscreenPlainSurface(ROAD_W, ROAD_H, D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM,
                                                    &g_pRoadSysmem, NULL))) {
        if (g_pRoadRT) { g_pRoadRT->Release(); g_pRoadRT = NULL; }
        if (g_pRoadSysmem) { g_pRoadSysmem->Release(); g_pRoadSysmem = NULL; }
    }
    return S_OK;
}

#define SETTINGS_CHECK_MS 2000         // how often the small settings files are looked at
#define CAPTURE_INTERVAL_MS 50
// left, top, right, bottom as fractions of the back buffer.
static float g_crop[4] = { 0.30f, 0.0f, 0.70f, 0.55f };

static float g_roadCrop[4] = { 0.0f, 0.40f, 1.0f, 0.92f };

// Full path of <game dir>\<name>; false when it is missing or unchanged since *seen.
static bool SettingsChanged(const char* name, char* path, FILETIME* seen) {
    DWORD n = GetModuleFileNameA(NULL, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return false;
    char* slash = strrchr(path, '\\');
    if (!slash) return false;
    strcpy_s(slash + 1, MAX_PATH - (slash + 1 - path), name);
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &a)) return false;
    if (CompareFileTime(&a.ftLastWriteTime, seen) == 0) return false;
    *seen = a.ftLastWriteTime;
    return true;
}

// Reads "left top right bottom" fractions from <game dir>\<name> into out[4].
static void LoadCropFile(const char* name, float* out, FILETIME* seen) {
    char path[MAX_PATH];
    if (!SettingsChanged(name, path, seen)) return;
    FILE* f = NULL;
    if (fopen_s(&f, path, "r") != 0 || !f) return;
    float v[4];
    if (fscanf_s(f, "%f %f %f %f", &v[0], &v[1], &v[2], &v[3]) == 4
            && v[0] >= 0 && v[1] >= 0 && v[2] <= 1 && v[3] <= 1 && v[2] > v[0] && v[3] > v[1]) {
        for (int i = 0; i < 4; ++i) out[i] = v[i];
    }
    fclose(f);
}

// Re-read while the game runs, so crops can be tuned without a restart. The colour feed
// shows a zoomed part of the screen (2026-11-24): squeezing the whole screen into
// 320x320 left a light 30 m away 2-4 pixels wide.
static void LoadSettings() {
    static FILETIME seenCrop = {}, seenRoad = {}, seenMode = {};
    LoadCropFile("gtasa_camera_crop.txt", g_crop, &seenCrop);
    LoadCropFile("gtasa_camera_road_crop.txt", g_roadCrop, &seenRoad);
    char path[MAX_PATH];
    FILE* f = NULL;
    int mode, pace;
    if (SettingsChanged("gtasa_camera_mode.txt", path, &seenMode)
            && fopen_s(&f, path, "r") == 0 && f) {
        // "<capture mode> <frames ahead>"
        int got = fscanf_s(f, "%d %d", &mode, &pace);
        if (got >= 1 && mode >= CAPTURE_WAIT && mode <= CAPTURE_NEXT_SCENE) g_mode = mode;
        if (got >= 2 && pace >= 0 && pace <= 2) g_pace = pace;
        fclose(f);
    }
}

static UINT64 MicroSeconds() {
    static LARGE_INTEGER freq = {};
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (UINT64)(t.QuadPart * 1000000.0 / freq.QuadPart);
}

// Shrinks the crop (fractions) of the back buffer into rt, on the graphics card.
static bool TakePicture(IDirect3DDevice9* pDev, IDirect3DSurface9* pBackBuffer, const float* frac,
                        IDirect3DSurface9* rt) {
    D3DSURFACE_DESC desc;
    RECT crop = { 0, 0, 0, 0 };
    RECT* pSrc = NULL;
    if (SUCCEEDED(pBackBuffer->GetDesc(&desc))) {
        crop.left = (LONG)(frac[0] * desc.Width);
        crop.top = (LONG)(frac[1] * desc.Height);
        crop.right = (LONG)(frac[2] * desc.Width);
        crop.bottom = (LONG)(frac[3] * desc.Height);
        if (crop.right > crop.left + 8 && crop.bottom > crop.top + 8
                && crop.right <= (LONG)desc.Width && crop.bottom <= (LONG)desc.Height)
            pSrc = &crop;
    }
    return SUCCEEDED(pDev->StretchRect(pBackBuffer, pSrc, rt, NULL, D3DTEXF_LINEAR));
}

// Copies a finished picture into its shared-memory block, stamped with when it was taken.
static bool Publish(IDirect3DSurface9* sysmem, int w, int h, UINT64* pFrameId, UINT64* pTimestamp,
                    UINT64* pUnix, UINT32* pSeq, BYTE* pixels, UINT64* counter) {
    D3DLOCKED_RECT lr;
    if (FAILED(sysmem->LockRect(&lr, NULL, D3DLOCK_READONLY))) return false;
    InterlockedIncrement((LONG*)pSeq);
    MemoryBarrier();
    BYTE* dst = pixels;
    for (int y = 0; y < h; ++y) {
        const BYTE* row = (const BYTE*)lr.pBits + y * lr.Pitch;
        for (int x = 0; x < w; ++x) {
            *dst++ = row[x * 4 + 2];   // R
            *dst++ = row[x * 4 + 1];   // G
            *dst++ = row[x * 4 + 0];   // B
        }
    }
    sysmem->UnlockRect();
    *pFrameId = ++(*counter);
    *pTimestamp = g_takenTick;
    *pUnix = g_takenUnix;
    MemoryBarrier();
    InterlockedIncrement((LONG*)pSeq);
    return true;
}

static bool HasRgb() { return g_pRgb && g_pRgbRT && g_pRgbSysmem; }
static bool HasRoad() { return g_pRoad && g_pRoadRT && g_pRoadSysmem; }

static void PublishAll() {
    if (HasRgb())
        Publish(g_pRgbSysmem, RGB_W, RGB_H, &g_pRgb->frame_id, &g_pRgb->timestamp_ms, &g_pRgb->unix_ms,
                &g_pRgb->commit_seq, g_pRgb->pixels, &g_rgbFrameId);
    if (HasRoad())
        Publish(g_pRoadSysmem, ROAD_W, ROAD_H, &g_pRoad->frame_id, &g_pRoad->timestamp_ms, &g_pRoad->unix_ms,
                &g_pRoad->commit_seq, g_pRoad->pixels, &g_roadFrameId);
    g_state = IDLE;
    if (g_pStats) { g_pStats->captures++; g_pStats->wait_frames += g_stateFrames; }
}

// Asks the card to copy the pictures to main memory. Only reading them waits.
static void AskForCopies(IDirect3DDevice9* pDev) {
    bool ok = (!HasRgb() || SUCCEEDED(pDev->GetRenderTargetData(g_pRgbRT, g_pRgbSysmem)))
           && (!HasRoad() || SUCCEEDED(pDev->GetRenderTargetData(g_pRoadRT, g_pRoadSysmem)));
    if (ok && g_pCopyDone) ok = SUCCEEDED(g_pCopyDone->Issue(D3DISSUE_END));
    g_state = ok ? ASKED : IDLE;
}

// Reads the pictures once the copy has arrived; never waits for it.
static void CollectCopies() {
    HRESULT hr = g_pCopyDone ? g_pCopyDone->GetData(NULL, 0, 0) : S_OK;
    if (hr == S_OK) {
        PublishAll();
    } else if (FAILED(hr) || g_stateFrames > COPY_GIVE_UP_FRAMES) {
        g_state = IDLE;
        if (g_pStats) g_pStats->gave_up++;
    }
}

// The 84x84 grey feed is no longer captured (2026-11-29): nothing reads it. Its shared
// memory block still exists so old readers fail cleanly.
static void StartCapture(IDirect3DDevice9* pDev) {
    if (!g_pSHM) return;
    if ((!g_pDownscaleRT || !g_pSysmemSurface) && FAILED(CreateSurfaces(pDev))) return;
    if (g_mode < 0) return;                        // the offline test without pictures
    // Stamped before the copy: on a full card the copy itself may have to wait.
    UINT64 tick = (UINT64)(GetTickCount64() - g_startTime), unixMs = UnixMs();
    IDirect3DSurface9* pBackBuffer = NULL;
    if (FAILED(pDev->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &pBackBuffer))) return;
    bool ok = (HasRgb() || HasRoad())
           && (!HasRgb() || TakePicture(pDev, pBackBuffer, g_crop, g_pRgbRT))
           && (!HasRoad() || TakePicture(pDev, pBackBuffer, g_roadCrop, g_pRoadRT));
    pBackBuffer->Release();
    if (!ok) return;
    g_takenTick = tick;
    g_takenUnix = unixMs;
    g_stateFrames = 0;
    g_state = TAKEN;
    if (g_mode == CAPTURE_NEXT_SCENE) return;     // Hooked_BeginScene goes on
    AskForCopies(pDev);
    if (g_state == ASKED && (g_mode == CAPTURE_WAIT || !g_pCopyDone)) PublishAll();
}

// Waits until the card has finished the frame g_pace frames back (at most PACE_MAX_US).
#define PACE_MAX_US 40000
// ~0.5 ms of real sleep. Sleep(0) here kept a whole core busy, and processor and graphics share
// one power budget on a laptop.
static void Nap() {
    static HANDLE timer = CreateWaitableTimerExW(NULL, NULL, 2 /* high resolution */, TIMER_ALL_ACCESS);
    LARGE_INTEGER t;
    t.QuadPart = -5000;
    if (timer && SetWaitableTimer(timer, &t, 0, NULL, NULL, FALSE)) WaitForSingleObject(timer, 5);
    else Sleep(0);
}

static void KeepPace() {
    if (g_pace <= 0 || !g_pFrameDone[0] || !g_pFrameDone[1]) return;
    int now = g_paceFrame & 1, wait = (g_pace == 1) ? 1 - now : now;   // one or two frames back
    ++g_paceFrame;
    if (g_paceIssued[wait]) {
        UINT64 t0 = MicroSeconds();
        while (g_pFrameDone[wait]->GetData(NULL, 0, D3DGETDATA_FLUSH) == S_FALSE
               && MicroSeconds() - t0 < PACE_MAX_US)
            Nap();
        g_paceIssued[wait] = false;
        if (g_pStats) g_pStats->pace_us += MicroSeconds() - t0;
    }
    g_paceIssued[now] = SUCCEEDED(g_pFrameDone[now]->Issue(D3DISSUE_END));
}

static HRESULT WINAPI Hooked_Present(
    IDirect3DDevice9* pDev,
    const RECT* pSourceRect,
    const RECT* pDestRect,
    HWND hDestWindowOverride,
    const RGNDATA* pDirtyRegion
) {
    // One capture per CAPTURE_INTERVAL_MS (the policy reads ~12.5 frames/s), and only
    // one at a time. See CAPTURE_WAIT for why nothing here may wait for the card.
    static ULONGLONG s_nextCapture = 0, s_nextSettings = 0;
    UINT64 t0 = MicroSeconds(), t1;
    ULONGLONG now = GetTickCount64();
    if (now >= s_nextSettings) { s_nextSettings = now + SETTINGS_CHECK_MS; LoadSettings(); }
    ++g_stateFrames;
    if (g_state == ASKED) CollectCopies();
    else if (g_state == TAKEN) AskForCopies(pDev);
    t1 = MicroSeconds();
    if (g_state == IDLE && now >= s_nextCapture) {
        // Keep the beat (20/s) instead of drifting by part of a frame each time.
        s_nextCapture = (now - s_nextCapture < CAPTURE_INTERVAL_MS) ? s_nextCapture + CAPTURE_INTERVAL_MS
                                                                    : now + CAPTURE_INTERVAL_MS;
        StartCapture(pDev);
    }
    if (g_pStats) {
        UINT64 t2 = MicroSeconds();
        g_pStats->mode = g_mode;
        g_pStats->pace = g_pace;
        g_pStats->presents++;
        g_pStats->collect_us += t1 - t0;
        g_pStats->copy_us += t2 - t1;
        if (t2 - t0 > g_pStats->worst_us) g_pStats->worst_us = t2 - t0;
    }
    KeepPace();
    return g_origPresent(pDev, pSourceRect, pDestRect, hDestWindowOverride, pDirtyRegion);
}

static HRESULT WINAPI Hooked_BeginScene(IDirect3DDevice9* pDev) {
    if (g_state == TAKEN && g_mode == CAPTURE_NEXT_SCENE) {
        UINT64 t0 = MicroSeconds();
        AskForCopies(pDev);
        if (g_state == ASKED && !g_pCopyDone) PublishAll();
        if (g_pStats) {
            UINT64 us = MicroSeconds() - t0;
            g_pStats->collect_us += us;
            if (us > g_pStats->worst_us) g_pStats->worst_us = us;
        }
    }
    return g_origBeginScene(pDev);
}

static HRESULT WINAPI Hooked_Reset(
    IDirect3DDevice9* pDev,
    D3DPRESENT_PARAMETERS* pPresentationParameters
) {
    ReleaseSurfaces();
    HRESULT hr = g_origReset(pDev, pPresentationParameters);
    return hr;
}

static DWORD WINAPI InitHookThread(LPVOID) {
    // Wait for GTA SA RenderWare engine to initialize D3D9 device pointer at 0xC97C28
    IDirect3DDevice9** ppDev = GAME_DEVICE_PTR;
    while (!*ppDev) {
        Sleep(50);
    }
    g_pDevice = *ppDev;

    // Create named shared memory block
    g_hMapFile = CreateFileMappingA(
        INVALID_HANDLE_VALUE,
        NULL,
        PAGE_READWRITE,
        0,
        sizeof(CameraFrameSHM),
        SHM_NAME("GTASA_Camera_SHM")
    );
    if (g_hMapFile) {
        g_pSHM = (CameraFrameSHM*)MapViewOfFile(
            g_hMapFile,
            FILE_MAP_ALL_ACCESS,
            0,
            0,
            sizeof(CameraFrameSHM)
        );
        if (g_pSHM) {
            g_pSHM->width = TARGET_W;
            g_pSHM->height = TARGET_H;
            g_pSHM->frame_id = 0;
            g_startTime = GetTickCount64();
        }
    }

    g_hRgbMapFile = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                                       sizeof(CameraRgbSHM), SHM_NAME("GTASA_Camera_RGB_SHM"));
    if (g_hRgbMapFile) {
        g_pRgb = (CameraRgbSHM*)MapViewOfFile(g_hRgbMapFile, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(CameraRgbSHM));
        if (g_pRgb) {
            g_pRgb->width = RGB_W;
            g_pRgb->height = RGB_H;
            g_pRgb->channels = 3;
            g_pRgb->frame_id = 0;
        }
    }

    g_hRoadMapFile = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                                        sizeof(CameraRoadSHM), SHM_NAME("GTASA_Camera_Road_SHM"));
    if (g_hRoadMapFile) {
        g_pRoad = (CameraRoadSHM*)MapViewOfFile(g_hRoadMapFile, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(CameraRoadSHM));
        if (g_pRoad) {
            g_pRoad->width = ROAD_W;
            g_pRoad->height = ROAD_H;
            g_pRoad->channels = 3;
            g_pRoad->frame_id = 0;
        }
    }

    g_hStatsMapFile = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                                         sizeof(CameraStatsSHM), SHM_NAME("GTASA_Camera_Stats"));
    if (g_hStatsMapFile)
        g_pStats = (CameraStatsSHM*)MapViewOfFile(g_hStatsMapFile, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(CameraStatsSHM));

    // Hook VTable: index 16 = Reset, index 17 = Present
    void** vtable = *(void***)g_pDevice;
    DWORD oldProtect;

    VirtualProtect(&vtable[16], sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProtect);
    g_origReset = (Reset_t)vtable[16];
    vtable[16] = (void*)Hooked_Reset;
    VirtualProtect(&vtable[16], sizeof(void*), oldProtect, &oldProtect);

    // and 41 = BeginScene, before Present so that no picture waits for a hook not there yet
    VirtualProtect(&vtable[41], sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProtect);
    g_origBeginScene = (BeginScene_t)vtable[41];
    vtable[41] = (void*)Hooked_BeginScene;
    VirtualProtect(&vtable[41], sizeof(void*), oldProtect, &oldProtect);
    VirtualProtect(&vtable[17], sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProtect);
    g_origPresent = (Present_t)vtable[17];
    vtable[17] = (void*)Hooked_Present;
    VirtualProtect(&vtable[17], sizeof(void*), oldProtect, &oldProtect);

    return 0;
}

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        CreateThread(NULL, 0, InitHookThread, NULL, 0, NULL);
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        // The game is closing: its device may be gone already, and Windows frees the rest.
        if (lpvReserved != NULL) return TRUE;
        ReleaseSurfaces();
        if (g_pSHM) {
            UnmapViewOfFile(g_pSHM);
            g_pSHM = NULL;
        }
        if (g_hMapFile) {
            CloseHandle(g_hMapFile);
            g_hMapFile = NULL;
        }
        if (g_pRgb) {
            UnmapViewOfFile(g_pRgb);
            g_pRgb = NULL;
        }
        if (g_hRgbMapFile) {
            CloseHandle(g_hRgbMapFile);
            g_hRgbMapFile = NULL;
        }
    }
    return TRUE;
}
