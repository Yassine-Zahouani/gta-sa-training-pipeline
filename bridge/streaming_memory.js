// Streaming memory (2026-12-09): the game streams world textures into a fixed
// budget (CStreaming::ms_memoryAvailable at 0x8A5A80, GTA SA 1.0 US), ~50 MB by
// default. SA Proper Roads' HD road textures overflow it: roads and buildings
// flicker or go missing. 512 MB is safe with the Large Address Aware flag set on
// gta_sa.exe (backup of the original exe: D:\games\mods\backup\gta_sa.exe.orig).
// Deployed as CLEO\streaming_memory[mem].js (the [mem] suffix allows Memory.*).
const STREAMING_MEMORY_ADDR = 0x8A5A80;
const STREAMING_MEMORY_BYTES = 512 * 1024 * 1024;
const before = Memory.ReadI32(STREAMING_MEMORY_ADDR, false);
Memory.WriteI32(STREAMING_MEMORY_ADDR, STREAMING_MEMORY_BYTES, true);
log("GTA_SA_DIAG [streaming] memory budget " + Math.round(before / 1048576) + " MB -> "
    + Math.round(Memory.ReadI32(STREAMING_MEMORY_ADDR, false) / 1048576) + " MB");
