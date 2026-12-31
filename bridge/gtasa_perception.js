// CLEO Redux perception companion for the GTA San Andreas bridge.
//
// PURPOSE: give the AI driver (a) a human perspective and (b) sensor detection.
// It is deliberately a SEPARATE script from gtasa_bridge.js so that the telemetry
// path - which is verified against real sessions - keeps its read-only contract and
// cannot be destabilised by anything here.
//
// Install: copy to <game>/CLEO/gtasa_perception.js
// Read it back with:  python -m src.gta_sa.perception --log "<game>/cleo_redux.log"
//
// What it does, and why each piece is chosen:
//
//   CAMERA   Camera.SetFirstPersonInCarMode(true)   [0822, vanilla]
//            Gives the AI the same view a human driver gets. Vanilla opcode, takes no
//            enum arguments, so it avoids the enum-import requirement entirely.
//            Restored automatically once the player leaves the vehicle.
//            SUSPECT (2026-10-21, second live session): with photos already disabled
//            the game STILL crashed ~2.2 s after entering a vehicle - and the first
//            crashed session died at the same point after its photos had just been
//            taken. "Crash shortly after entering a vehicle with a first-person
//            script" is a historically reported pattern (GTAForums First-Person Mod
//            thread; CrashInfo's SA 1.0 US list); camera is the only stateful call
//            here, rays/sphere queries are read-only, so CAMERA_PERSPECTIVE can be
//            turned off alone to bisect. TRACE_STAGES below pinpoints the exact
//            last call completed before the crash in every session.
//
//   PHOTOS   Camera.TakePhoto(false)                [0A1E, CLEO 4 core]
//            DISABLED (CAPTURE_PHOTOS = false). It worked - three captures landed in
//            "GTA San Andreas User Files\Gallery" - but on 2026-10-21 the game CRASHED
//            seconds after the third capture: 3 TakePhoto calls, 3 gallery JPEGs, then
//            the log ends with no clean "host shut down" line. TakePhoto is the only
//            frame-capture path CLEO Redux offers here, so vision training needs a
//            different idea (external capture or an ASI-side framebuffer read).
//            NOTE: this is a CLEO 4 core opcode, NOT the NewOpcodes-only range that
//            made Car.getPedals() throw on this install.
//
//   RAYS     World.IsLineOfSightClear(...)          [06BD, vanilla]
//            A fan of line-of-sight probes at two ranges, which is a cheap obstacle
//            sensor. The richer World.ProcessLineOfSight lives on the `Sf` interface
//            (0BFF) and NO Sf plugin is installed here, so it is deliberately not used.
//
//   ENTITIES Char.storeClosestEntities()            [0AB5, vanilla]
//            The engine itself returns the closest ambient vehicle and ped (ignoring
//            script-created entities), so this script never recurses the entity pool
//            itself. Retired after crashes #3/#4/#5 (all native crashes while reading
//            handles obtained from World.GetRandomCarInSphereNoSave /
//            World.GetRandomCharInSphere - including Char.getCoordinates() dying on a
//            returned ped handle and the car handle crashing the same way).
//
//   FRAME    Everything is expressed in the vehicle's own frame using the forward
//            vector (Car.getForwardX/getForwardY), not from a heading angle, so no
//            radians-vs-degrees assumption is baked in. The raw world delta is also
//            emitted so the convention can be checked from data rather than trusted.
//
// OUTPUT   One JSON line per tick on its own channel, GTA_SA_PERCEPT, which contains
//          neither GTA_SA_BRIDGE nor GTA_SA_DIAG as a substring - so the telemetry
//          reader ignores these lines entirely instead of mistaking them for records.
//
// SAFETY   This script does not write game memory and does not inject input. The
//          crash-safe image path is EXTERNAL: run src.gta_sa.image_capture in a
//          separate process to capture the normal desktop window. This script's
//          in-game camera and photo calls remain disabled by default; no image API is
//          added here because those calls have already caused native crashes.

const PERCEPT_PREFIX = "GTA_SA_PERCEPT ";
const DIAG_PREFIX = "GTA_SA_DIAG ";

// --- configuration ---------------------------------------------------------
const CAMERA_PERSPECTIVE = false;  // disabled: external desktop capture is safer
const TRACE_STAGES = false;        // true during crash bisection: log each tick's stage so
                                   // the exact last completed call survives in the log.
                                   // Costs the game ~3 ms on every tick (2026-12-22).
// Ped detection is DISABLED by default after crashes #4/#5 (2026-10-21): the game
// died inside Char.getCoordinates() on entity handles our script had obtained by
// recursing the pool itself (GetRandomCharInSphere for #4, GetRandomCarInSphereNoSave
// for #5) - native crashes no JS try/catch can stop. The retired opcodes are gone;
// the opt-in ped path below now runs through the game's own Char.storeClosestEntities
// query [0AB5], the same engine call that produces the (now sensor) nearest car.
// Re-enabling it is a deliberate isolated experiment, not a default.
// Test hook: the offline harness sets USE_PED_SEARCH_OVERRIDE=1 to exercise the
// code path; in-game that global is absent, so the safe default stands.
// In live game with mem companion, ped search can be enabled via USE_PED_SEARCH_LIVE
const USE_PED_SEARCH = typeof USE_PED_SEARCH_OVERRIDE !== "undefined"
  ? Boolean(USE_PED_SEARCH_OVERRIDE)
  : false;
// Nearest car/ped entity reporting is DISABLED by default after crash #6
// (2026-10-26): the game died inside Car.getCoordinates() on a storeClosestEntities
// carHandle the moment CJ entered a script-spawned vehicle in the training sandbox
// - the same crash family as #4/#5, but now on the engine's own query. The
// distinguishing condition: the training control script clears ALL ambient
// traffic (density 0 + ClearArea), so the closest-entity search runs in a
// degenerate empty world and returns a handle with no live car behind it. A JS
// try/catch cannot stop that native crash. With no traffic by design, the sensor
// could never report a real contact anyway, so it is skipped, not probed;
// obstacles come from the LiDAR fan and the road-node lane geometry instead.
// Re-enabling is an opt-in experiment that must be retried in a world with live
// ambient traffic. Test hook: offline harness sets ENABLE_CLOSEST_SENSORS_OVERRIDE=1.
const ENABLE_CLOSEST_SENSORS = typeof ENABLE_CLOSEST_SENSORS_OVERRIDE !== "undefined"
  ? Boolean(ENABLE_CLOSEST_SENSORS_OVERRIDE)
  : false;
const PERCEPT_INTERVAL_MS = 50;    // sensor tick (20 Hz matching game frame rate)
const PHOTO_INTERVAL_MS = 1000;    // screenshot rate: ~1 file/sec => ~60 MB/hr at most
const RAY_ANGLES_DEG = [-135.0, -90.0, -45.0, 0, 45.0, 90.0, 135.0, 180.0]; // 360 deg coverage, 51.4 deg spacing
const RAY_RANGES = [12, 40];       // metres: near + far obstacle bands
// Collision-sensing contract: 8 angle slots x 2 probe slots = 16 ray values, the
// exact layout the live policy consumes (observation dims 7-22). Changing this
// shape invalidates every saved checkpoint's input layer, so densify coverage
// by CHANGING what the two slots measure, never their count:
//   slot 0 - NEAR probe : 12 m band at LOW height 0.35 m, launched from 3.2 m
//     ahead. The low band catches collidables the old single 0.6 m fan passed
//     straight over (kerb lips, gutter ramps, low fences, cones, parked bikes);
//     the 3.2 m launch is past our own bumper at that height - the same own-car
//     box rule the 0.6 m fan already learned (crash #? see 2026-10-21 notes).
//   slot 1 - FAR probe  : 40 m band at 0.6 m from 2.5 m ahead - the horizon band
//     the policy was trained on.
// Both slots probe buildings + cars + chars + objects (rayClear), so every
// collidable class in the game blocks them; nothing can slip through the fan
// unless it is smaller than the angular spacing at that range or under 0.35 m
// (kerbs of that size are covered by the virtual road-boundary geometry instead).
const RAY_PROBES = [
  { range: 12, height: 0.35, start: 3.2 },   // near + low
  { range: 40, height: 0.6, start: 2.5 },    // far + horizon
];
// Rays start this far FORWARD of the vehicle, along its heading. Evidence
// (2026-10-21 long session, 10,470 frames): rays launched at the player's own
// coordinates are inside our own car's collision box, and the car's own body
// blocked every frontal ray (-30/0/+30 deg read 0.000 clear at BOTH ranges in
// every frame of a 35-minute drive, while +-90 deg rays that exit the box
// sideways read mostly clear). Starting outside our own box is what makes
// "road ahead" a real feature instead of a constant.
const RAY_START_OFFSETS = RAY_PROBES.map((probe) => probe.start); // legacy mirror
const SENSOR_RADIUS = 60;          // entity search radius, metres
const SELF_EXCLUDE = 2.5;          // entities this close are us (or our own driver)
// Opcode 0D5A exists in the Sanny Builder GTA SA 1.0 opcode database, but is
// absent from this CLEO Redux sa.d.ts runtime API. Only use an explicitly injected
// adapter (offline harness or future verified host adapter); otherwise unavailable.
const TRAFFIC_LIGHTS_ADAPTER = (typeof TrafficLightsAdapter !== "undefined")
  ? TrafficLightsAdapter
  : null;
const OFF_VEHICLE_TICKS = 5;       // ticks out of the car before restoring the camera

// Stage tracing so a crash scene can be read: each in-vehicle tick logs one line
// per stage then the percept frame itself, so the last "stage:" line that appears
// is the stage that never finished. Only meaningful while TRACE_STAGES is true.
// NOTE on entity handles deliberately NOT released: the sphere-search results are
// ambient entities the script never spawned. "MarkAsNoLongerNeeded" is documented as
// script-owned-entity lifecycle (gtamods 01C2/01C3); blindly marking search results
// would risk marking the player's own car (they share the pool survey) and it is
// reported nowhere that it fixes a crash here. If leak-crash evidence ever shows
// up (many minutes into sessions rather than seconds), evaluate it carefully then.

let sequence = 0;
let offVehicleTicks = 0;
let cameraApplied = false;
let pedSkipNote = false;
let closestSkipNote = false;
let rayOffsetNoted = false;
const probeResult = {};      // capability -> true (works) / false (unavailable)
const failureLogged = {};    // capability -> true once its failure has been printed

function note(message) {
  log(DIAG_PREFIX + "[perception] " + message);
}

function trace(stage) {
  if (!TRACE_STAGES) return;
  note("stage t" + tickCounter + ": " + stage);
}

function describeError(error) {
  if (error && error.message) return String(error.message);
  return String(error);
}

// Report a failure once per capability. Repeating it at 5 Hz would bury the log;
// staying silent would make an unavailable sensor indistinguishable from "nothing
// there", which is the failure this project keeps rediscovering.
// Any thrown call also records the capability as unavailable, so it is skipped
// afterwards rather than retried on every tick.
function failOnce(capability, error) {
  probeResult[capability] = false;
  if (failureLogged[capability]) return;
  failureLogged[capability] = true;
  note("UNAVAILABLE " + capability + ": " + describeError(error)
       + " (this capability will be omitted)");
}

// Mark a capability as working, and say so once so a live session shows which
// sensors actually came up.
function markWorking(capability) {
  if (probeResult[capability] !== undefined) return;
  probeResult[capability] = true;
  note("ok " + capability);
}

function available(capability) {
  return probeResult[capability] === true;
}

function num(value) {
  return (typeof value === "number" && isFinite(value)) ? value : 0;
}

function round3(value) {
  return Math.round(num(value) * 1000) / 1000;
}

// Probe a capability once and remember whether it works. Only used where probing
// has no side effect.
function probe(capability, call) {
  if (probeResult[capability] !== undefined) return probeResult[capability];
  try {
    call();
    markWorking(capability);
    return true;
  } catch (error) {
    failOnce(capability, error);
    return false;
  }
}

function resolvePlayer() {
  try {
    const ped = new Player(0).getChar();
    if (!ped) throw new Error("Player(0).getChar() returned nothing");
    return ped;
  } catch (error) {
    failOnce("new Player(0).getChar()", error);
    return null;
  }
}

function sensorOrigin(ped) {
  try {
    const c = ped.getCoordinates();
    return { x: num(c.x), y: num(c.y), z: num(c.z) };
  } catch (error) {
    failOnce("ped.getCoordinates()", error);
    return null;
  }
}

// --- sensors ---------------------------------------------------------------

// Fires one line-of-sight probe. Returns 1.0 when the path is clear, 0.0 when
// blocked, and 0.5 when the call itself failed. 0.5 is kept distinct from 0.0 on
// purpose: reading a broken sensor as "the road is blocked" would invent obstacles
// the policy then learns to avoid.
function rayClear(origin, x2, y2, z2) {
  try {
    const clear = World.IsLineOfSightClear(
      origin.x, origin.y, origin.z, x2, y2, z2,
      true,   // checkBuildings
      true,   // checkCars
      true,   // checkChars
      true,   // checkObjects
      false   // checkParticles
    );
    markWorking("World.IsLineOfSightClear");
    return clear === true ? 1.0 : 0.0;
  } catch (error) {
    failOnce("World.IsLineOfSightClear", error);
    return 0.5;
  }
}

// ---------------------------------------------------------------------------
// Ground filtering (2026-12-09), as a real LiDAR's ground segmentation does: a ray
// that runs level with the car hits the road itself where it rises ahead (the foot
// of a ramp or a hill), and the policy braked on ramps for that "obstacle" (user
// report). A blocked ray is cast again with its far end raised to the ground there
// plus the probe height; if that one is clear, the blocker was the road surface.
// Cars, people and objects on the slope still block the raised ray.
const GROUND_FILTER_MAX_RISE_M = 8.0;    // more than this above the ray: a wall/hill, keep blocked
// 2026-12-23: with a bridge deck above the far end, the raised ray passed OVER a person or car on the
// road below it (tests/test_gta_sa_ramp_rays.py). So the blocker must really be the road: ground at the
// point where the level ray stops.
const GROUND_HIT_STEPS = 5;
const GROUND_HIT_TOLERANCE_M = 0.4;
function hitIsGround(pStart, pEnd) {
  let lo = 0.0;
  let hi = 1.0;
  const at = (k) => ({ x: pStart.x + (pEnd.x - pStart.x) * k, y: pStart.y + (pEnd.y - pStart.y) * k,
                       z: pStart.z + (pEnd.z - pStart.z) * k });
  for (let k = 0; k < GROUND_HIT_STEPS; k += 1) {
    const mid = (lo + hi) / 2;
    const p = at(mid);
    if (rayClear(pStart, p.x, p.y, p.z) === 1.0) lo = mid; else hi = mid;
  }
  const hit = at(hi);
  const gz = World.GetGroundZFor3DCoord(hit.x, hit.y, hit.z + 1.0);
  return typeof gz === "number" && isFinite(gz) && gz >= hit.z - GROUND_HIT_TOLERANCE_M;
}
function groundFiltered(pStart, pEnd, height, blocked) {
  try {
    if (typeof World.GetGroundZFor3DCoord !== "function") return blocked;
    const gz = World.GetGroundZFor3DCoord(pEnd.x, pEnd.y, pEnd.z + GROUND_FILTER_MAX_RISE_M);
    if (typeof gz !== "number" || !isFinite(gz)) return blocked;
    const endZ = gz + height;
    if (endZ <= pEnd.z || endZ - pEnd.z > GROUND_FILTER_MAX_RISE_M) return blocked;
    if (rayClear(pStart, pEnd.x, pEnd.y, endZ) !== 1.0) return blocked;
    return hitIsGround(pStart, pEnd) ? 1.0 : blocked;
  } catch (error) {
    failOnce("ray ground filter", error);
    return blocked;
  }
}

// LiDAR Ray Visualizer
// Draws the 7-ray fan as dotted corona chains in 3D world space each tick.
//
// Uses Fx.DrawCorona (opcode 024F) -- confirmed available in this CLEO build.
// Misc.DrawLine is 2D screen-pixel only, so it is not used.
// Each ray is rendered as LIDAR_DOTS coronas spaced along its length:
//   e.g. 5 dots at 8 m, 16 m, 24 m, 32 m, 40 m for the 40-m far probe.
// Color: GREEN = clear (no obstacle in far band), RED = blocked.
// All coronas vanish after one frame (GTA draw-per-tick model -- no cleanup).
// Toggle: flip LIDAR_VIS_ENABLED to false to kill the overlay cheaply.
// ---------------------------------------------------------------------------
const LIDAR_VIS_ENABLED = false; // set false to disable the overlay (disabled per Phase 7 for performance; enable for short diagnostics)
const LIDAR_CORONA_SIZE = 1.5;   // metres -- large enough to spot while driving
const LIDAR_DOTS = 5;            // number of dots per ray (evenly spaced)

function drawLidarRays(origin, headingRad, rays, vehicle) {
  if (!LIDAR_VIS_ENABLED) return;
  const probe = RAY_PROBES[1];  // far band: 40 m
  const hasOffset = vehicle && typeof vehicle.getOffsetInWorldCoords === "function";
  const startX = origin.x + Math.sin(headingRad) * probe.start;
  const startY = origin.y + Math.cos(headingRad) * probe.start;
  const startZ = origin.z + probe.height;

  for (let i = 0; i < RAY_ANGLES_DEG.length; i += 1) {
    const relRad = (RAY_ANGLES_DEG[i] * Math.PI) / 180;
    const angleRad = headingRad + relRad;
    const farClear = rays[i] && rays[i][1] === 1;
    const r = farClear ? 0 : 220;
    const g = farClear ? 220 : 0;

    for (let d = 1; d <= LIDAR_DOTS; d += 1) {
      const frac = d / LIDAR_DOTS;
      const dist = probe.range * frac;
      let dotX, dotY, dotZ;
      if (hasOffset) {
        const localX = Math.sin(relRad) * dist;
        const localY = probe.start + Math.cos(relRad) * dist;
        const pt = vehicle.getOffsetInWorldCoords(localX, localY, probe.height);
        dotX = pt.x; dotY = pt.y; dotZ = pt.z;
      } else {
        dotX = startX + Math.sin(angleRad) * dist;
        dotY = startY + Math.cos(angleRad) * dist;
        dotZ = startZ;
      }
      const size = LIDAR_CORONA_SIZE * (1.0 - frac * 0.4);
      try {
        Fx.DrawCorona(dotX, dotY, dotZ, size, 1, 0, r, g, 0);
        markWorking("Fx.DrawCorona");
      } catch (e) {
        failOnce("Fx.DrawCorona", e);
        return;
      }
    }
  }
}

// Ray distance (2026-12-18): World.IsLineOfSightClear only says clear / blocked, so a
// blocked ray is bisected RAY_DIST_STEPS times to find where it first hits, like a real
// lidar return. ray_dist[i][j] = that point as a fraction of the probe range (1 = clear,
// -1 = the call failed); resolution range / 2^steps (12 m: 0.75 m, 40 m: 2.5 m). The
// binary `rays` stay as they were (the teacher and the rewards use them).
// 2026-12-19: 4 steps on every ray slowed the sensor step 0.083 -> 0.116 s. Now 3 steps
// (12 m: 1.5 m, 40 m: 5 m) and each tick refines half the angles (alternating), the other
// half keeps its value from 50 ms before.
const RAY_DIST_STEPS = 3;
let lastRayDist = [];
let rayDistParity = 0;
function rayHitFraction(pStart, pEnd) {
  let lo = 0.0;
  let hi = 1.0;
  for (let k = 0; k < RAY_DIST_STEPS; k += 1) {
    const mid = (lo + hi) / 2;
    const c = rayClear(pStart, pStart.x + (pEnd.x - pStart.x) * mid, pStart.y + (pEnd.y - pStart.y) * mid,
                       pStart.z + (pEnd.z - pStart.z) * mid);
    if (c === 0.5) return -1;
    if (c === 1.0) lo = mid; else hi = mid;
  }
  return round3((lo + hi) / 2);
}

function castFan(origin, headingRad, vehicle) {
  const rays = [];
  const dists = [];
  rayDistParity = 1 - rayDistParity;
  if (rayOffsetNoted === false) {
    rayOffsetNoted = true;
    note("ray fan: " + RAY_PROBES.length + " bands per angle ["
         + RAY_PROBES.map((probe) => probe.range + "m@" + probe.height).join(", ")
         + "], 3D vehicle chassis orientation aligned");
  }
  const hasOffset = vehicle && typeof vehicle.getOffsetInWorldCoords === "function";

  for (let i = 0; i < RAY_ANGLES_DEG.length; i += 1) {
    const relRad = (RAY_ANGLES_DEG[i] * Math.PI) / 180;
    const angleRad = headingRad + relRad;
    const row = [];
    const distRow = [];
    for (let r = 0; r < RAY_PROBES.length; r += 1) {
      const probe = RAY_PROBES[r];
      let pStart, pEnd;
      if (hasOffset) {
        // Vehicle local coordinates: +X is right, +Y is forward, +Z is up
        const localStartX = 0;
        const localStartY = probe.start;
        const localZ = probe.height;
        const localEndX = Math.sin(relRad) * probe.range;
        const localEndY = probe.start + Math.cos(relRad) * probe.range;
        pStart = vehicle.getOffsetInWorldCoords(localStartX, localStartY, localZ);
        pEnd = vehicle.getOffsetInWorldCoords(localEndX, localEndY, localZ);
      } else {
        const startX = origin.x + Math.sin(headingRad) * probe.start;
        const startY = origin.y + Math.cos(headingRad) * probe.start;
        const startZ = origin.z + probe.height;
        pStart = { x: startX, y: startY, z: startZ };
        pEnd = { x: startX + Math.sin(angleRad) * probe.range, y: startY + Math.cos(angleRad) * probe.range, z: startZ };
      }
      let clear = rayClear(pStart, pEnd.x, pEnd.y, pEnd.z);
      if (clear === 0.0) clear = groundFiltered(pStart, pEnd, probe.height, clear);
      row.push(clear);
      const prev = lastRayDist[i] && lastRayDist[i].length > r ? lastRayDist[i][r] : null;
      const refine = (i % 2) === rayDistParity || prev === null || prev === 1.0 || prev === -1;
      distRow.push(clear === 1.0 ? 1.0 : (clear === 0.5 ? -1 : (refine ? rayHitFraction(pStart, pEnd) : prev)));
    }
    rays.push(row);
    dists.push(distRow);
  }
  lastRayDist = dists;
  return rays;
}

// Front fan (2026-12-22, src/gta_sa/lidar_gap.py): extra beams to the front, only while the
// script-owned traffic is on (no cost otherwise). Pedestrians stepping off the kerb pass between
// the 0 and 45 degree rays. Metres to the first hit; FAN_RANGE_M = clear, -1 = failed.
const FAN_ANGLES_DEG = [-50, -35, -24, -16, -10, -5, 0, 5, 10, 16, 24, 35, 50];   // + = right
const FAN_RANGE_M = 25;
const FAN_START_M = 2.5;
const FAN_STEPS = 4;
const FAN_HEIGHT_M = 0.6;
function castFrontFan(vehicle) {
  if (!vehicle || typeof vehicle.getOffsetInWorldCoords !== "function") return null;
  const out = [];
  const pStart = vehicle.getOffsetInWorldCoords(0, FAN_START_M, FAN_HEIGHT_M);
  for (const deg of FAN_ANGLES_DEG) {
    const a = (deg * Math.PI) / 180;
    const pEnd = vehicle.getOffsetInWorldCoords(Math.sin(a) * FAN_RANGE_M,
                                                FAN_START_M + Math.cos(a) * FAN_RANGE_M, FAN_HEIGHT_M);
    let clear = rayClear(pStart, pEnd.x, pEnd.y, pEnd.z);
    if (clear === 0.0) clear = groundFiltered(pStart, pEnd, FAN_HEIGHT_M, clear);
    if (clear !== 0.0) { out.push(clear === 1.0 ? FAN_RANGE_M : -1); continue; }
    let lo = 0.0, hi = 1.0;
    for (let k = 0; k < FAN_STEPS; k += 1) {
      const mid = (lo + hi) / 2;
      const c = rayClear(pStart, pStart.x + (pEnd.x - pStart.x) * mid, pStart.y + (pEnd.y - pStart.y) * mid,
                         pStart.z + (pEnd.z - pStart.z) * mid);
      if (c === 1.0) lo = mid; else hi = mid;
    }
    out.push(round3(((lo + hi) / 2) * FAN_RANGE_M));
  }
  return out;
}

// Local-frame transform: front is along the vehicle's forward vector, left is +90deg.
// Emitting raw delta too means a wrong sign convention is detectable from data.
function toLocal(dx, dy, forwardX, forwardY) {
  const len = Math.sqrt(forwardX * forwardX + forwardY * forwardY) || 1;
  const fx = forwardX / len;
  const fy = forwardY / len;
  return {
    front: round3(dx * fx + dy * fy),
    left: round3(dx * -fy + dy * fx),
    range: round3(Math.sqrt(dx * dx + dy * dy))
  };
}

function describeEntity(handle, origin, forwardX, forwardY, wantSpeed, wantModel) {
  trace("coords");
  const c = handle.getCoordinates();
  const d = Math.sqrt((c.x - origin.x) ** 2 + (c.y - origin.y) ** 2 + (c.z - origin.z) ** 2);
  // The closest-entity query can return the vehicle we are driving (or our own
  // driver), so anything overlapping our own position is discarded rather than
  // reported as a mysterious contact exactly where we are. Beyond SENSOR_RADIUS the
  // game's own "closest" search has no radius argument, so the sensor keeps its
  // documented range by discarding instead of reporting something the schema never
  // advertised.
  if (d <= SELF_EXCLUDE || d > SENSOR_RADIUS) return null;
  let speed = 0;
  if (wantSpeed) {
    trace("speed");
    try {
      speed = num(handle.getSpeed());
    } catch (error) {
      failOnce("Car.getSpeed", error);
    }
  }
  let model = -1;
  if (wantModel) {
    trace("model");
    if (typeof handle.getModel === "function") {
      model = handle.getModel();
    }
  }
  return {
    ...toLocal(c.x - origin.x, c.y - origin.y, forwardX, forwardY),
    range: round3(d),                 // after toLocal: its flat range hid the height (2026-12-23)
    speed: round3(speed),
    model: model
  };
}

// --- script-owned traffic (traffic phase, 2026-12-13) --------------------------
// docs/TRAFFIC_PHASE_PLAN.md. Ambient density stays 0 (it crashed the game in
// 2026-10, crash #7 family); instead this script creates civilian cars with NPC
// drivers (Task.CarDriveWander, mode 0: keeps lane, stops for cars and red lights)
// and walking pedestrians around the player, and deletes them when far away. Every
// handle is ours, so the nearest-car / nearest-ped sensors read our own lists, never
// the engine's closest-entity query (crash #6). OFF unless the file
// <game dir>/gtasa_traffic_on.txt exists (checked every ~5 s), so deploying this
// script changes nothing until traffic is switched on.
const TRAFFIC_FLAG_FILE = "gtasa_traffic_on.txt";
const TRAFFIC_FLAG_CHECK_TICKS = 100;          // 5 s at 50 ms ticks
const TRAFFIC_UPDATE_TICKS = 10;               // spawn / despawn pass every 0.5 s
// Density (2026-12-22): 6 cars + 6 pedestrians, or more while one of these files exists as well.
const TRAFFIC_NORMAL = { cars: 6, peds: 6 };
const TRAFFIC_LEVELS = [
  { file: "gtasa_traffic_18.txt", cars: 18, peds: 12 },
  { file: "gtasa_traffic_12.txt", cars: 12, peds: 10 },
];
const TRAFFIC_COUNT_TICKS = 600;               // note the real numbers every 30 s
// Civilian sedans / coupes / SUVs only: no police, emergency, taxi or gang models.
const TRAFFIC_CAR_MODELS = [400, 401, 404, 405, 410, 421, 426, 445, 466, 467, 507, 516, 529, 540, 547, 550, 551, 585];
const TRAFFIC_PED_MODELS = [[4, 7], [4, 14], [4, 15], [4, 20], [5, 9], [5, 10], [5, 12], [5, 13]];  // [pedType, model]
const TRAFFIC_CAR_SPAWN_M = [35, 110];
const TRAFFIC_CAR_DESPAWN_M = 170;
const TRAFFIC_PED_SPAWN_M = [12, 55];
const TRAFFIC_PED_DESPAWN_M = 90;
const TRAFFIC_MIN_SPACING_M = 14;
const TRAFFIC_LANE_RIGHT_M = 2.7;
const STANDOFF_PASSES = 8;                      // 4 s of 0.5 s passes
const TRAFFIC_NPC_SPEED = 11.0;                // m/s cruise for NPC drivers
const IN_LANE_HALF_M = 2.5;                    // "ahead of us" corridor for the sensors
const trafficCars = [];                        // { car, driver }
const trafficPeds = [];                        // { ped }
let trafficOn = false;
let trafficWant = TRAFFIC_NORMAL;

function trafficFlag(file) {
  try {
    return typeof Fs !== "undefined" && Fs.DoesFileExist(file);
  } catch (error) {
    failOnce("Fs.DoesFileExist", error);
    return false;
  }
}

function loadModel(id) {
  try {
    if (Streaming.HasModelLoaded(id)) return true;
    Streaming.RequestModel(id);
    Streaming.LoadAllModelsNow();
    return Streaming.HasModelLoaded(id);
  } catch (error) {
    failOnce("Streaming", error);
    return false;
  }
}

function exists(cls, handle) {
  try {
    return Boolean(handle) && cls.DoesExist(handle) && !cls.IsDead(handle);
  } catch (error) {
    return false;
  }
}

function safeDelete(handle) {
  try { if (handle) handle.delete(); } catch (error) { failOnce("traffic.delete", error); }
}

function clearTraffic() {
  for (const t of trafficCars.splice(0)) { safeDelete(t.driver); safeDelete(t.car); }
  for (const t of trafficPeds.splice(0)) safeDelete(t.ped);
}

function distXY(handle, origin) {
  const c = handle.getCoordinates();
  return Math.hypot(c.x - origin.x, c.y - origin.y);
}

function tooClose(list, key, x, y) {
  for (const t of list) {
    try {
      const c = t[key].getCoordinates();
      if (Math.hypot(c.x - x, c.y - y) < TRAFFIC_MIN_SPACING_M) return true;
    } catch (error) { /* stale handle: dropped on the next pass */ }
  }
  return false;
}

function randomPoint(origin, range) {
  const a = Math.random() * 2 * Math.PI;
  const d = range[0] + Math.random() * (range[1] - range[0]);
  return { x: origin.x + d * Math.sin(a), y: origin.y + d * Math.cos(a) };
}

function spawnTrafficCar(origin) {
  const p = randomPoint(origin, TRAFFIC_CAR_SPAWN_M);
  const node = Path.GetClosestCarNodeWithHeading(p.x, p.y, origin.z);
  if (!node || isNaN(node.nodeX)) return;
  const d = Math.hypot(node.nodeX - origin.x, node.nodeY - origin.y);
  if (d < TRAFFIC_CAR_SPAWN_M[0] || d > TRAFFIC_CAR_SPAWN_M[1]) return;
  if (tooClose(trafficCars, "car", node.nodeX, node.nodeY)) return;
  const model = TRAFFIC_CAR_MODELS[Math.floor(Math.random() * TRAFFIC_CAR_MODELS.length)];
  if (!loadModel(model)) return;
  // Nodes lie on the centre line: put the car in the right lane for its heading. Left on the
  // line, some drove at us in our own lane and both stood nose to nose (2026-12-22).
  const heading = ((node.angle % 360) + 360) % 360;
  const h = heading * Math.PI / 180;               // forward (-sin, cos), right (cos, sin)
  const car = Car.Create(model, node.nodeX + TRAFFIC_LANE_RIGHT_M * Math.cos(h),
                         node.nodeY + TRAFFIC_LANE_RIGHT_M * Math.sin(h), node.nodeZ + 1.0);
  Streaming.MarkModelAsNoLongerNeeded(model);
  if (!car) return;
  car.setHeading(heading);
  const driver = Char.CreateRandomAsDriver(car);
  Task.CarDriveWander(driver, car, TRAFFIC_NPC_SPEED, 0);
  trafficCars.push({ car: car, driver: driver });
}

function spawnTrafficPed(origin) {
  const p = randomPoint(origin, TRAFFIC_PED_SPAWN_M);
  const node = Path.GetClosestCharNode(p.x, p.y, origin.z);
  if (!node || isNaN(node.nodeX)) return;
  const d = Math.hypot(node.nodeX - origin.x, node.nodeY - origin.y);
  if (d < TRAFFIC_PED_SPAWN_M[0] || d > TRAFFIC_PED_SPAWN_M[1]) return;
  const pick = TRAFFIC_PED_MODELS[Math.floor(Math.random() * TRAFFIC_PED_MODELS.length)];
  if (!loadModel(pick[1])) return;
  const ped = Char.Create(pick[0], pick[1], node.nodeX, node.nodeY, node.nodeZ + 1.0);
  Streaming.MarkModelAsNoLongerNeeded(pick[1]);
  if (!ped) return;
  Task.WanderStandard(ped);
  trafficPeds.push({ ped: ped });
}

// A traffic car standing nose to nose with us in our lane: neither can go on, take it away.
function inStandoff(t, origin, forwardX, forwardY) {
  const c = t.car.getCoordinates();
  const at = toLocal(c.x - origin.x, c.y - origin.y, forwardX, forwardY);
  const h = t.car.getHeading() * Math.PI / 180;
  const facingUs = -Math.sin(h) * forwardX + Math.cos(h) * forwardY < -0.7;
  const blocked = facingUs && at.front > 0 && at.front < 14 && Math.abs(at.left) < IN_LANE_HALF_M
    && t.car.getSpeed() < 0.5;
  t.standoff = blocked ? (t.standoff || 0) + 1 : 0;
  return t.standoff >= STANDOFF_PASSES;
}

function trafficTick(origin, forwardX, forwardY) {
  if (tickCounter % TRAFFIC_FLAG_CHECK_TICKS === 1) {      // first tick, then every 5 s
    const want = trafficFlag(TRAFFIC_FLAG_FILE);
    const level = want && TRAFFIC_LEVELS.find((l) => trafficFlag(l.file)) || TRAFFIC_NORMAL;
    if (want !== trafficOn || want && level !== trafficWant) {
      trafficOn = want;
      trafficWant = level;
      note("traffic " + (want ? "ON: " + level.cars + " cars, " + level.peds + " pedestrians" : "OFF"));
      if (!want) clearTraffic();
    }
  }
  if (!trafficOn || !origin || tickCounter % TRAFFIC_UPDATE_TICKS !== 0) return;
  try {
    for (let i = trafficCars.length - 1; i >= 0; i--) {
      const t = trafficCars[i];
      if (!exists(Car, t.car) || distXY(t.car, origin) > TRAFFIC_CAR_DESPAWN_M
          || inStandoff(t, origin, forwardX, forwardY)) {
        if (t.standoff >= STANDOFF_PASSES) note("traffic: head-on standoff cleared");
        safeDelete(t.driver); safeDelete(t.car); trafficCars.splice(i, 1);
      }
    }
    for (let i = trafficPeds.length - 1; i >= 0; i--) {
      const t = trafficPeds[i];
      if (!exists(Char, t.ped) || distXY(t.ped, origin) > TRAFFIC_PED_DESPAWN_M) {
        safeDelete(t.ped); trafficPeds.splice(i, 1);
      }
    }
    // One spawn of each kind per pass keeps the frame time flat.
    if (trafficCars.length < trafficWant.cars) spawnTrafficCar(origin);
    if (trafficPeds.length < trafficWant.peds) spawnTrafficPed(origin);
    if (tickCounter % TRAFFIC_COUNT_TICKS === 0) {
      const near = trafficCars.filter((t) => distXY(t.car, origin) < 50).length;
      note("traffic now: " + trafficCars.length + " cars (" + near + " within 50 m), " + trafficPeds.length + " pedestrians");
    }
    markWorking("traffic");
  } catch (error) {
    failOnce("traffic", error);
  }
}

// On the road above or below ours, not on a slope of our own: people in the street under a freeway
// counted as run over while the car drove on the freeway (2026-12-23).
function onOtherLevel(at, origin) {
  return Math.abs(at.z - origin.z) > 3.0 + 0.25 * Math.hypot(at.x - origin.x, at.y - origin.y);
}

// Nearest tracked entity for the sensors: the closest one ahead in our corridor
// (what the driver must react to), else the closest overall.
function nearestTracked(list, key, cls, origin, forwardX, forwardY, isCar) {
  let ahead = null, any = null;
  for (const t of list) {
    if (!exists(cls, t[key])) continue;
    let e = null;
    try {
      if (onOtherLevel(t[key].getCoordinates(), origin)) continue;
      e = describeEntity(t[key], origin, forwardX, forwardY, isCar, isCar);
    } catch (error) {
      failOnce("traffic.describe", error);
    }
    if (!e) continue;
    if (e.front > 0 && Math.abs(e.left) < IN_LANE_HALF_M && (!ahead || e.front < ahead.front)) ahead = e;
    if (!any || e.range < any.range) any = e;
  }
  return ahead || any;
}

// Nearest car/ped via the game's own query instead of our own pool recursion.
// History that shapes this: crash #3 died in the sphere-search stage and crash #4
// died in Char.getCoordinates() on a GetRandomCharInSphere handle, and crash #5 did
// the same for the car handle — all native crashes, all after a handle our script
// recursed out of the entity pool ourselves. STORE_CLOSEST_ENTITIES [0AB5, vanilla]
// lets the engine pick the closest ambient car and ped (ignoring script-own entities)
// the way Rockstar's own scripts use it, so the handle lifecycle belongs to the
// game. Traces make any residual crash name the exact call.
function nearestToPlayer(playerChar, origin, forwardX, forwardY) {
  const out = { car: null, ped: null };

  if (trafficOn) {
    out.car = nearestTracked(trafficCars, "car", Car, origin, forwardX, forwardY, true);
    out.ped = nearestTracked(trafficPeds, "ped", Char, origin, forwardX, forwardY, false);
    return out;
  }

  if (!ENABLE_CLOSEST_SENSORS) {
    if (closestSkipNote === false) {
      closestSkipNote = true;
      note("nearest car/ped search disabled: opt-in experiment only, see script header "
           + "(crash #6: Car.getCoordinates on a storeClosestEntities handle in the "
           + "cleared-traffic sandbox; sources re-enable via ENABLE_CLOSEST_SENSORS_OVERRIDE)");
    }
    return out;
  }

  trace("closest-search");
  let found = null;
  try {
    found = playerChar.storeClosestEntities();
    markWorking("Char.storeClosestEntities");
  } catch (error) {
    found = null;
    failOnce("Char.storeClosestEntities", error);
  }
  trace(found ? "closest-found" : "closest-none");
  if (!found) return out;

  if (found.carHandle && found.carHandle.getCoordinates) {
    try {
      out.car = describeEntity(found.carHandle, origin, forwardX, forwardY, true, true);
    } catch (error) {
      failOnce("storeClosestEntities/car-parse", error);
    }
  }
  trace("car-done");

  if (!USE_PED_SEARCH) {
    if (pedSkipNote === false) {
      pedSkipNote = true;
      note("ped search disabled: opt-in experiment only, see script header "
           + "(2026-10-21 crashes #4/#5 died on sphere-search handles)");
    }
    return out;
  }

  if (found.charHandle && found.charHandle.getCoordinates) {
    try {
      out.ped = describeEntity(found.charHandle, origin, forwardX, forwardY, false, false);
    } catch (error) {
      failOnce("storeClosestEntities/ped-parse", error);
    }
  }
  trace("ped-done");

  return out;
}

// --- road & damage (RL reward inputs) ---------------------------------------

// Lane position from the game's own road geometry: opcode 03D3 returns the path
// node closest to the sensor origin plus the node's heading. The heading is the
// road's direction of travel, so the lateral offset of the vehicle relative to
// it IS the lane position, and the angle between the vehicle's forward and the
// node heading is wrong-way driving. Convention note: `left` is positive on the
// LEFT of the road direction, measured with the same (sin, cos) convention as
// the vehicle's own forward vector; the raw node fields are emitted alongside
// so the convention can be checked from data instead of trusted.
//
// INTERFACE NOTE (verified 2026-10-22 in cleo/.config/sa.json): the path-node
// commands live in the `Path` class (GET_CLOSEST_CAR_NODE_WITH_HEADING,
// id 03D3, class "Path"), NOT in `World`. Calling World.<member> threw
// "not a function" through the whole 2026-10-22 session, so every road frame
// was null while the in-game runtime ran fine. The offline harness had made the
// same mistake by mocking the call under World, which is why the bug passed the
// tests and failed only in the game.
// Game headings (car and path node alike) may run counter-clockwise, giving a
// forward of (-sin h, cos h), while every formula here assumes (sin h, cos h),
// the convention of the measured forward vector. Mixing them mirrors east-west
// roads: `left` flips sign and `dir_err_deg` reads 180 while driving correctly.
// -1 = counter-clockwise (GTA's documented convention), +1 = clockwise.
// Calibrated once from the car's own heading vs its measured forward vector.
let headingSign = -1;
let headingSignCalibrated = false;

function calibrateHeadingSign(vehicle, forwardX) {
  if (headingSignCalibrated || !vehicle || typeof vehicle.getHeading !== "function") return;
  try {
    const sinH = Math.sin((num(vehicle.getHeading()) * Math.PI) / 180);
    // Only an east/west-facing car tells the two conventions apart.
    if (Math.abs(sinH) < 0.5 || Math.abs(forwardX) < 0.3) return;
    headingSign = (sinH * forwardX > 0) ? 1 : -1;
    headingSignCalibrated = true;
    note("heading convention calibrated: " + (headingSign > 0 ? "clockwise" : "counter-clockwise"));
  } catch (error) {
    failOnce("vehicle.getHeading", error);
  }
}

function readRoad(origin, headingRad) {
  if (probeResult["Path.GetClosestCarNodeWithHeading"] === false) return null;
  try {
    const node = Path.GetClosestCarNodeWithHeading(origin.x, origin.y, origin.z);
    markWorking("Path.GetClosestCarNodeWithHeading");
    if (!node || typeof node.nodeX !== "number") return null;
    // UNIT BUG (caught 2026-10-22 from the recorded session): 03D3 returns the
    // node heading in DEGREES, not radians. The previous revision used the raw
    // value as if it were radians, so `Math.sin/cos` ran on a degree count and
    // every derived quantity (`front`, `left`, `dir_err_deg`) was garbage while
    // `node_angle_rad` itself was emitted out of the parser's [-10, 10] radian
    // bound. The degree->radian conversion is applied once, here, so every
    // downstream term and the emitted field agree on radians. The sign converts
    // the game heading into the forward-vector convention (see headingSign).
    const angleRad = (headingSign * num(node.angle) * Math.PI) / 180;
    const dirX = Math.sin(angleRad), dirY = Math.cos(angleRad);
    const dx = origin.x - num(node.nodeX);
    const dy = origin.y - num(node.nodeY);
    const err = Math.atan2(Math.sin(headingRad - angleRad), Math.cos(headingRad - angleRad));
    return {
      node_x: round3(num(node.nodeX)),
      node_y: round3(num(node.nodeY)),
      node_angle_rad: round3(angleRad),
      front: round3(dx * dirX + dy * dirY),
      left: round3(dx * -dirY + dy * dirX),
      dir_err_deg: round3((err * 180) / Math.PI)
    };
  } catch (error) {
    failOnce("World.GetClosestCarNodeWithHeading", error);
    return null;
  }
}

// Vehicle damage from the exhaustible well-being of the car itself (op 0227).
// A health drop between two ticks means SOMETHING hit our car (another vehicle,
// a pedestrian, a wall) - the game does not expose the impactor's kind through a
// documented API (GET-car-damage-of-last... is a CLEO extension here, not
// installed). One punish term runs for any impact; separating "hit a car" from
// "hit a pedestrian" is a future sensor problem, and the reward contract keeps
// them under the single `damaged` flag until a verified kind source exists.
let lastHealth = null;
let lastVehiclePos = null;
// Traffic lights hold no stored state: gta_sa.exe 1.0 US computes both signal
// groups from the game clock every time (0x156e5b0 / 0x15620d0, see
// reports/ghidra_perception_findings.md section 3). The emitted keys keep their
// historical names: `ns` = signal group 1, `we` = signal group 2 (the group a
// road link obeys is in its navi record in data\Paths\NODES*.DAT, not its axis).
// 0 green, 1 amber, 2 red. The riot/cheat "all green" overrides are not modelled.
// (The previous version read 0x00B7CE74, which is a player-state field.)
const GAME_TIMER_MS_ADDR = 0x00B7CB84; // CTimer ms clock read by the light functions

function lightPhases(gameTimeMs) {
  const t = (gameTimeMs >>> 1) & 0x3FFF;
  const group1 = t < 5000 ? 0 : (t < 6000 ? 1 : 2);
  const group2 = t < 6000 ? 2 : (t < 11000 ? 0 : (t < 12000 ? 1 : 2));
  return { ns: group1, we: group2 };
}

function readGameTimeMs() {
  if (typeof Memory !== "undefined" && typeof Memory.ReadU32 === "function") {
    try {
      const v = Memory.ReadU32(GAME_TIMER_MS_ADDR);
      if (typeof v === "number" && isFinite(v)) return v >>> 0;
    } catch (error) {
      failOnce("Memory.ReadU32(game timer)", error);
    }
  }
  if (typeof Clock !== "undefined" && typeof Clock.GetGameTimer === "function") {
    try {
      const v = Clock.GetGameTimer();
      if (typeof v === "number" && isFinite(v)) return v >>> 0;
    } catch (error) {
      failOnce("Clock.GetGameTimer", error);
    }
  }
  return null;
}

function readTrafficLights() {
  if (TRAFFIC_LIGHTS_ADAPTER && typeof TRAFFIC_LIGHTS_ADAPTER.read === "function") {
    try {
      const state = TRAFFIC_LIGHTS_ADAPTER.read();
      if (state && [0, 1, 2].includes(state.ns) && [0, 1, 2].includes(state.we)) {
        return { available: true, ns: state.ns, we: state.we };
      }
    } catch (error) {
      failOnce("traffic-lights adapter", error);
    }
  }
  const now = readGameTimeMs();
  if (now === null) return { available: false, ns: null, we: null };
  const phases = lightPhases(now);
  return { available: true, ns: phases.ns, we: phases.we };
}

// The vehicle's applied controls, written by player input or by the game's AI
// driver (gta_sa.exe 0x437c2e) into the vehicle struct: the exact expert action
// when the autopilot drives. Offsets: reports/ghidra_perception_findings.md s.1.
const VEH_STEER = 0x494, VEH_GAS = 0x49C, VEH_BRAKE = 0x4A0, VEH_FLAGS = 0x428;
// Per-wheel ground contact of a car (gta_sa.exe 0x6a4af0): surface id byte at
// 0x747 + 0x2C*i (ids index data\surfinfo.dat), suspension compression float at
// 0x7D4 + 4*i, below 1.0 while the wheel touches the ground.
const WHEEL_SURFACE_BASE = 0x747, WHEEL_COLPOINT_STRIDE = 0x2C, WHEEL_COMPRESSION_BASE = 0x7D4;

function vehiclePointer(vehicle) {
  if (!vehicle || typeof Memory === "undefined"
      || typeof Memory.GetVehiclePointer !== "function" || typeof Memory.ReadFloat !== "function") {
    return 0;
  }
  const ptr = Memory.GetVehiclePointer(vehicle);
  return (typeof ptr === "number" && ptr) ? ptr : 0;
}

// Surface id under each wheel, or -1 for a wheel in the air. This is the car
// (CAutomobile) layout; bikes and boats differ, and this install has no
// subclass opcode (0E12 is CLEO+) to tell them apart. Training uses a Buffalo.
function readWheelSurfaces(vehicle) {
  try {
    const ptr = vehiclePointer(vehicle);
    if (!ptr) return null;
    const out = [];
    for (let i = 0; i < 4; i += 1) {
      const compression = Memory.ReadFloat(ptr + WHEEL_COMPRESSION_BASE + 4 * i);
      const surface = Memory.ReadU8(ptr + WHEEL_SURFACE_BASE + WHEEL_COLPOINT_STRIDE * i);
      out.push(typeof compression === "number" && compression < 1.0 ? (surface | 0) : -1);
    }
    markWorking("wheel surfaces");
    return out;
  } catch (error) {
    failOnce("wheel surfaces", error);
    return null;
  }
}

function readControls(vehicle) {
  try {
    const ptr = vehiclePointer(vehicle);
    if (!ptr) return null;
    const steer = Memory.ReadFloat(ptr + VEH_STEER);
    const gas = Memory.ReadFloat(ptr + VEH_GAS);
    const brake = Memory.ReadFloat(ptr + VEH_BRAKE);
    const flags = Memory.ReadU8(ptr + VEH_FLAGS);
    if (![steer, gas, brake].every((v) => typeof v === "number" && isFinite(v))) return null;
    markWorking("vehicle controls");
    return {
      steer: round3(steer),
      gas: round3(gas),
      brake: round3(brake),
      handbrake: ((flags | 0) & 0x20) !== 0
    };
  } catch (error) {
    failOnce("vehicle controls", error);
    return null;
  }
}

function readCarHealth(ped) {
  try {
    const vehicle = ped.getCarIsUsing();
    if (!vehicle || typeof vehicle.getHealth !== "function") return null;
    const health = vehicle.getHealth();
    if (typeof health !== "number" || !isFinite(health)) return null;
    // The car wrapper is rebuilt every tick, so the vehicle itself cannot be
    // compared between calls. A position jump no car can make between ticks
    // (top speed is ~9 m per 200 ms tick) means we are now reading a DIFFERENT
    // vehicle - its health is unrelated to the last one, so reset the baseline
    // rather than reporting a phantom damage event on the swap.
    let swapped = false;
    try {
      const c = vehicle.getCoordinates();
      if (lastVehiclePos) {
        const jump = Math.sqrt((c.x - lastVehiclePos.x) ** 2 + (c.y - lastVehiclePos.y) ** 2);
        swapped = jump > 25.0;
      }
      lastVehiclePos = { x: c.x, y: c.y };
    } catch (error) {
      failOnce("vehicle.getCoordinates", error);
    }
    if (swapped) lastHealth = null;
    const damaged = lastHealth !== null && health < lastHealth - 0.5;
    lastHealth = health;
    return { health: Math.round(health), damaged: damaged === true };
  } catch (error) {
    failOnce("vehicle.getHealth", error);
    return null;
  }
}

// --- camera ----------------------------------------------------------------

function applyCamera(inVehicle) {
  if (inVehicle) {
    try {
      Camera.SetBehindPlayer();
      return "third-person";
    } catch (error) {
      failOnce("Camera.SetBehindPlayer", error);
      return "unavailable";
    }
  }
  return "default";
}

// Dead photo code removed: see external desktop capture documentation

// --- tick ------------------------------------------------------------------

let tickCounter = 0;

function perceive() {
  tickCounter += 1;
  const ped = resolvePlayer();
  if (!ped) return;

  let inVehicle = false;
  try {
    inVehicle = ped.isInAnyCar() === true;
  } catch (error) {
    failOnce("ped.isInAnyCar()", error);
    return;
  }

  let position = null;
  try {
    const pos = ped.getCoordinates();
    if (pos && typeof pos.x === "number") {
      position = { x: round3(pos.x), y: round3(pos.y), z: round3(pos.z) };
    }
  } catch (error) {
    failOnce("ped.getCoordinates()", error);
  }
  trace("position");

  const camState = applyCamera(inVehicle);

  if (!inVehicle) {
    // Perception only means something while driving; report idleness rather than
    // emitting empty frames that would read as "clear road ahead".
    if (tickCounter % 25 === 0) note("idle: player not in a vehicle");
    return;
  }

  const origin = sensorOrigin(ped);
  if (!origin) return;
  trace("origin");

  let forwardX = 0, forwardY = 0;
  let vehicle = null;
  try {
    vehicle = ped.getCarIsUsing();
    if (vehicle) {
      forwardX = num(vehicle.getForwardX());
      forwardY = num(vehicle.getForwardY());
    }
  } catch (error) {
    failOnce("vehicle.getForwardX/getForwardY", error);
  }
  trace("forward");

  let headingRad = 0;
  try {
    headingRad = Math.atan2(forwardX, forwardY);
  } catch (error) {
    headingRad = 0;
  }

  const rays = castFan(origin, forwardX !== 0 || forwardY !== 0 ? headingRad : 0, vehicle);
  trace("rays");
  drawLidarRays(origin, forwardX !== 0 || forwardY !== 0 ? headingRad : 0, rays, vehicle);
  trace("lidar-vis");
  trafficTick(origin, forwardX, forwardY);
  trace("traffic");
  const frontFan = trafficOn ? castFrontFan(vehicle) : null;
  trace("front-fan");
  const nearby = nearestToPlayer(ped, origin, forwardX, forwardY);
  trace("entities");
  calibrateHeadingSign(vehicle, forwardX);
  const road = readRoad(origin, headingRad);
  trace("road");
  const carHealth = readCarHealth(ped);
  trace("health");
  const trafficLights = readTrafficLights();
  trace("traffic-lights");
  const controls = readControls(vehicle);
  const wheelSurfaces = readWheelSurfaces(vehicle);
  let speed = null;
  try {
    if (vehicle && typeof vehicle.getSpeed === "function") {
      const v = vehicle.getSpeed();   // 02E3: metres per second of game time
      if (typeof v === "number" && isFinite(v) && v >= 0) speed = round3(v);
    }
  } catch (error) {
    failOnce("vehicle.getSpeed", error);
  }
  trace("controls");

  let photo = false;

  const nowMs = (typeof Date !== "undefined" && typeof Date.now === "function")
    ? Date.now()
    : (tickCounter * PERCEPT_INTERVAL_MS);

  const payload = {
    version: 1,
    sequence: sequence++,
    tick: tickCounter,
    timestamp_ms: nowMs,
    in_vehicle: true,
    camera: camState,
    // World position of the vehicle's own sensor origin. Needed by the offline
    // road-graph features (src/gta_sa/road_graph.py): the node graph cannot be
    // consulted without knowing where the car is.
    position: position,
    // Images are captured externally; this marker lets alignment code distinguish
    // them from unsafe in-game screenshots without changing game state.
    image_source: "external_desktop",
    forward: [round3(forwardX), round3(forwardY)],
    ray_angles_deg: RAY_ANGLES_DEG,
    ray_ranges: RAY_PROBES.map((p) => p.range),
    ray_probe_heights: RAY_PROBES.map((p) => p.height),
    ray_probe_starts: RAY_PROBES.map((p) => p.start),
    rays: rays,
    ray_dist: lastRayDist,
    front_fan: frontFan,
    nearest_car: nearby.car,
    nearest_ped: nearby.ped,
    road: road,
    car_health: carHealth,
    traffic_lights: trafficLights,
    controls: controls,
    wheel_surfaces: wheelSurfaces,
    speed: speed,
    photo: photo
  };

  trace("emit");
  log(PERCEPT_PREFIX + JSON.stringify(payload));
}

let hostName = "unresolved";
try {
  hostName = (typeof HOST === "undefined") ? "undefined" : String(HOST);
} catch (error) {
  hostName = "error:" + describeError(error);
}
note("photos disabled: Camera.TakePhoto crashed the game on 2026-10-21; dead code removed");
note("perception script loaded; host=" + hostName
     + "; camera=" + (CAMERA_PERSPECTIVE ? "on" : "off")
     + "; photos=off (external)");

setInterval(perceive, PERCEPT_INTERVAL_MS);
