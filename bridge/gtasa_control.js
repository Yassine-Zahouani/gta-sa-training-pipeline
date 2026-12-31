// CLEO Redux control companion: lets Python drive the game through the
// DOCUMENTED pad-emulation API, gated behind an enable flag, a dead-man timeout
// and an emergency disable. This is the action channel for RL training.
//
// Install: copy to <game>/CLEO/gtasa_control[mem].js   (separate file, opt-in).
//
// CRITICAL: the filename MUST contain [mem]. CLEO Redux rejects every Memory.*
// call (Allocate/Read*/Write*) from a script whose name lacks that literal, so
// without it this script halts on its first tick and the memory command channel
// is dead. That exact mistake shipped once: the control script was deployed as
// gtasa_control.js while the old copy ran as gtasa_control[mem].js, so the
// command channel never loaded and the stale copy kept running. See the
// installed game's cleo_redux.log: "READ_MEMORY is not allowed as the script's
// file name does not include [mem]". The bridge/perception scripts already use
// [mem] for the same reason.
//
// Transport reality: CLEO Redux has no socket and (fs=0) no file system, but the
// install's cleo.ini allows `mem=1`, and the documented `Memory.Allocate` ([not a
// game opcode - the Redux SDK] sa.d.ts 5152) returns a scratch block that NEITHER
// the game nor any script cares about. This script allocates the block, logs its
// address ONCE, and then Python writes actions into it via pymem while this
// script reads them every tick and writes an acknowledgement back. No game
// memory is touched other than this block we own, so no version-sensitive
// offsets are involved anywhere.
//
// Scratch block layout (little-endian, 64 bytes; protocol version 2):
//   0  u8   enable    (Python writes 1 to grant control, 0 to revoke/stop)
//   1  u8   status    (script writes: 1 applied, 2 dead-man timeout, 4 released)
//   2  u8   barrier   (legacy: always 0; Python's barrier_hit() reads it harmlessly)
//   3  u8   autopilot (Python one-shot command: 1 enable, 2 disable; script resets to 0)
//   4  u32  seq       (Python: command sequence token)
//   8  u32  heartbeat (Python: incremented on every send; staleness kills control)
//   12 f32  throttle  (>=0.1 gas [hold bound key], <=-0.1 brake; dead zone outside)
//   16 f32  steer     (>=0.1 right [D], <=-0.1 left [A]; dead zone outside)
//   20 u32  ack_seq   (script: last seq applied)
//   24 (padding)
//   32 f32 x5 spawn pose for CMD_CUSTOM_SPAWN (byte 3 = 250): x, y, z, nx, ny
//
// Autopilot: toggled by COMMAND over the scratch block (byte 3), not a hotkey.
// The driver is a scripted NPC with the documented drive task:
//   Char.CreateRandomAsDriver(car) + Task.CarDriveWander(ped, car, speed, mode)
// 05D2 (Task.CarDriveWander) is the only working path — car-level SetCruiseSpeed/
// SetDrivingStyle/WanderRandomly do not exist in this CLEO Redux install.
//
// Keys: resolved from the game's own bindings at load (GET_CONTROLLER_KEY
// [2085], same mechanism the telemetry bridge uses), falling back to W/S/A/D.
// The mapping is hinge-like: each axis picks ONE key (gas XOR brake, left XOR
// right), because holding both pedals of an axis is meaningless for driving.
//
// Safety behaviour:
//   * enable != 1 at any moment  -> release every key immediately, status=4.
//   * heartbeat stale for DEAD_MAN_TICKS (2.5 s) -> release keys, status=2.
//   * the script NEVER holds a key it has not verified enable==1 for this tick.
//
// Diagnostics go to the log on the GTA_SA_CONTROL channel (which no other
// parser treats as records), state changes only.

const CONTROL_PREFIX = "GTA_SA_CONTROL ";
const DIAG_PREFIX = "GTA_SA_DIAG ";

const CONTROL_TICK_MS = 20; // 50 Hz control loop to eliminate command ACK race conditions
// Configuration management: loads from external JSON if available, otherwise environment override / defaults
let externalConfig = {};
try {
  if (typeof Host !== "undefined" && typeof Host.GetConfig === "function") {
    externalConfig = Host.GetConfig() || {};
  } else if (typeof Config !== "undefined" && typeof Config.Read === "function") {
    externalConfig = Config.Read("control_config.json") || {};
  }
} catch (e) {}

// Test hook: offline test harness supplies DEAD_MAN_TICKS_OVERRIDE; config file supplies DEAD_MAN_TICKS
const DEAD_MAN_TICKS = (typeof DEAD_MAN_TICKS_OVERRIDE !== "undefined")
  ? Number(DEAD_MAN_TICKS_OVERRIDE)
  : Number(externalConfig.DEAD_MAN_TICKS || 600);
const THROTTLE_ON = 0.1;            // dead zone, symmetric
const STATUS_APPLIED = 1;
const STATUS_DEADMAN = 2;
const STATUS_RELEASED = 4;

const ACTION_VEHICLE_STEER_LEFT = 20;
const ACTION_VEHICLE_STEER_RIGHT = 21;
const ACTION_VEHICLE_ACCELERATE = 24;
const ACTION_VEHICLE_BRAKE = 25;
const ALT_KEY_PRIMARY = 0;
// VK codes: the documented keyboard defaults for SA vehicle controls.
const KEY_DEFAULT_GAS = 87;   // W
const KEY_DEFAULT_BRAKE = 83; // S
const KEY_DEFAULT_LEFT = 65;  // A
const KEY_DEFAULT_RIGHT = 68; // D

let address = null;
let lastHeartbeat = null;
let staleTicks = 0;
let lastSeq = null;
let heldKey = null;      // { pedal: key|null, steer: key|null }
let deadmanNoted = false;
const probeResult = {};
const failureLogged = {};

function note(message) {
  log(DIAG_PREFIX + "[control] " + message);
}

function describeError(error) {
  if (error && error.message) return String(error.message);
  return String(error);
}

function failOnce(capability, error) {
  probeResult[capability] = false;
  if (failureLogged[capability]) return;
  failureLogged[capability] = true;
  note("UNAVAILABLE " + capability + ": " + describeError(error));
}

function controlEvent(payload) {
  log(CONTROL_PREFIX + JSON.stringify(payload));
}

// --- memory access ----------------------------------------------------------

// 64 bytes, protocol version 2 (2026-11-25): bytes 32-51 carry a spawn pose
// (f32 x, y, z, nx, ny) for CMD_CUSTOM_SPAWN.
const MEMORY = 64; // scratch size in bytes
const PROTOCOL_VERSION = 2;
const SPAWN_OFFSET = 32;
const CMD_CUSTOM_SPAWN = 250;

function readU8(offset) {
  // vp is deliberately omitted: the scratch block is already writable after
  // Allocate, so no protection changes are ever needed on our own memory.
  const v = Memory.ReadU8(address + offset);
  return (typeof v === "number" && v >= 0) ? v : 0;
}

function readU32(offset) {
  const v = Memory.ReadU32(address + offset);
  return (typeof v === "number" && isFinite(v)) ? v >>> 0 : 0;
}

function readF32(offset) {
  const v = Memory.ReadFloat(address + offset);
  return (typeof v === "number" && isFinite(v)) ? v : 0.0;
}

function writeU8(offset, value) {
  Memory.WriteU8(address + offset, value & 0xff);
}

function writeU32(offset, value) {
  Memory.WriteU32(address + offset, value >>> 0);
}

function writeF32(offset, value) {
  Memory.WriteFloat(address + offset, value);
}

// --- key resolution ---------------------------------------------------------

function resolveKey(action, fallback, label) {
  try {
    const key = Pad.GetControllerKey(action, ALT_KEY_PRIMARY);
    if (typeof key === "number") return key;
    note("no key bound to " + label + "; using default VK " + fallback);
    return fallback;
  } catch (error) {
    note("binding lookup for " + label + " failed (" + describeError(error)
         + "); using default VK " + fallback);
    return fallback;
  }
}

let keys = null;
function resolveKeys() {
  keys = {
    gas: resolveKey(ACTION_VEHICLE_ACCELERATE, KEY_DEFAULT_GAS, "accelerate"),
    brake: resolveKey(ACTION_VEHICLE_BRAKE, KEY_DEFAULT_BRAKE, "brake"),
    left: resolveKey(ACTION_VEHICLE_STEER_LEFT, KEY_DEFAULT_LEFT, "steer left"),
    right: resolveKey(ACTION_VEHICLE_STEER_RIGHT, KEY_DEFAULT_RIGHT, "steer right"),
  };
  note("controls bound: gas=" + keys.gas + " brake=" + keys.brake
       + " left=" + keys.left + " right=" + keys.right);
  return keys;
}

// --- pad emulation ----------------------------------------------------------

const padFailed = () => probeResult["Pad"] === false;

function padHold(keyCode) {
  try {
    Pad.HoldKey(keyCode);
    return true;
  } catch (error) {
    failOnce("Pad", error);
    return false;
  }
}

function padRelease(keyCode) {
  try {
    Pad.ReleaseKey(keyCode);
    return true;
  } catch (error) {
    failOnce("Pad", error);
    return false;
  }
}

function applyKeys(target) {
  // HoldKey holds until ReleaseKey, so only deltas reach the game.
  let changed = false;
  for (const axis of ["pedal", "steer"]) {
    const current = heldKey ? heldKey[axis] : null;
    if (current !== target[axis]) {
      const released = current === null || padRelease(current);
      const pressed = released && (target[axis] === null || padHold(target[axis]));
      // Track only confirmed operations; on any failure stop the action loop.
      heldKey = Object.assign({}, heldKey, {[axis]: pressed ? target[axis] : null});
      changed = true;
      if (!pressed) return changed;
    }
  }
  return changed;
}

function releaseAll() {
  if (!heldKey) return;
  applyKeys({pedal: null, steer: null});
}

// --- main loop --------------------------------------------------------------

let tickCounter = 0;
let controlTimestamp = 0;  // monotonic tick counter for control ack timing

const PULSE_TICKS = 5;      // 5 x 20 ms = 100 ms duty-cycle window
const FULL_HOLD = 0.95;     // at or above this the key is simply held

function keyPulseOn(value) {
  const magnitude = Math.abs(value);
  if (magnitude >= FULL_HOLD) return true;
  const onTicks = Math.max(1, Math.round(magnitude * PULSE_TICKS));
  return (tickCounter % PULSE_TICKS) < onTicks;
}
let cachedCar = null;
let spawnCooldownTicks = 0;

// --- training view (2026-11-24) ---------------------------------------------
// While Python drives, hide the HUD and radar (the red health bar, green money
// text and radar sat where traffic lights appear in the colour camera) and
// optionally re-aim the chase camera for the training car so overhead lights
// stay in view up to the stop line. Restored when control is released.
// CAMERA_TWEAK: null = game default, else [distance mult, altitude mult, angle].
const CAMERA_TWEAK = null;
// DASH_CAM (2026-12-09): drive from a camera fixed to the car, front of the roof,
// looking down the road, like a real car's / RC car's front camera (the chase view's
// car body hid the road just ahead and where a junction's new road goes). Changes both
// camera feeds: the light and lane detectors need frames of it. null = chase camera.
// [x, y, z] camera offset from the car centre (m, y forward), then the point it looks
// at, same frame. (Camera.SetFirstPersonInCarMode left the chase view on: 2026-12-09.)
const DASH_CAM = [0.0, 0.4, 1.25, 0.0, 25.0, 0.6];
// ROBOT_CAM (2026-12-21): the RC robot's Pi camera as placed in its 3D design (mast front,
// 97 mm ahead of centre, 120 mm up), scaled x12 like the robot car model that replaces the
// Buffalo (modloader/ProjAI_robot). Used instead of DASH_CAM while <game dir>/ROBOT_CAM_FILE
// exists. Same downward pitch as DASH_CAM; the lens sits 1.44 m above the ground (dash: ~1.95 m).
const ROBOT_CAM = [0.0, 1.2, 0.70, 0.0, 26.2, 0.05];
const ROBOT_CAM_FILE = "gtasa_robot_cam.txt";
function dashCamOffsets() {
  try {
    if (typeof Fs !== "undefined" && Fs.DoesFileExist(ROBOT_CAM_FILE)) return ROBOT_CAM;
  } catch (e) {
    failOnce("robotCam", e);
  }
  return DASH_CAM;
}
const DASH_CAM_CHECK_TICKS = 15;
let dashCamNoted = false;
let lastDashCam = null;
let dashCamStale = true;               // set on every spawn / reset: attach to the new car
let trainingViewOn = false;

// DAYLIGHT_HOURS (2026-12-10): every spawn / reset sets the clock to a random hour in
// this range. Long data runs went through the game's 24-minute day: 28% of the dash
// camera road frames were too dark to show lane lines or kerbs, and the lane detector
// trained on them barely beat a constant guess. null = leave the clock alone.
const DAYLIGHT_HOURS = [8, 17];
function setDaylight() {
  if (!DAYLIGHT_HOURS) return;
  try {
    if (typeof Clock === "undefined" || typeof Clock.SetTimeOfDay !== "function") return;
    const span = DAYLIGHT_HOURS[1] - DAYLIGHT_HOURS[0] + 1;
    Clock.SetTimeOfDay(DAYLIGHT_HOURS[0] + Math.floor(Math.random() * span), Math.floor(Math.random() * 60));
  } catch (e) {
    failOnce("daylight", e);
  }
}

// Keep the dash camera on the car we drive (respawns make a new car).
// Player skin: the user's own sculpted character (modloader/ProjAI_me/torino.dff + .txd, replacing the
// unused special character "torino": loading a NEW file name as a special char crashes modloader),
// loaded into special-character slot 9 (model 298) while <game dir>/ME_SKIN_FILE exists.
// Applied only on foot: swapping a ped model inside a vehicle is not safe.
const ME_SKIN_FILE = "gtasa_me_skin.txt";
const ME_SKIN_SLOT = 9;
const ME_SKIN_MODEL = 290 + ME_SKIN_SLOT - 1;
// A new game builds CJ from his clothes, more than once, and stores the result in whatever
// model slot the player is using. Putting the skin on before that overwrote it with CJ's body,
// which nothing then animated: he lay flat on the ground (2026-12-22). So the skin waits until
// the player has had control for a while, and is loaded again when its slot was overwritten.
const ME_SKIN_CALM_CHECKS = 5;         // x 0.6 s with control and no fade
const ME_SKIN_MAX_REPAIRS = 5;
const MODEL_INFO_PTRS = 0x00A9B0C8;    // GTA SA 1.0 US
const STREAMING_REMOVE_MODEL = 0x004089A0;
let meSkinRequested = false;
let meSkinTick = 0;
let meSkinCalm = 0;
let meSkinVertices = 0;                // size of the mesh as loaded from our file; 0 = unknown
let meSkinRepairs = 0;
let meSkinClearSlot = false;

function skinModelInfo() {
  return Memory.ReadU32(MODEL_INFO_PTRS + 4 * ME_SKIN_MODEL, false);
}

// Vertices of the first body mesh in the skin's model slot (0 when the slot is empty).
function skinSlotVertices() {
  const info = skinModelInfo();
  const clump = info ? Memory.ReadU32(info + 0x1C, false) : 0;
  const link = clump ? Memory.ReadU32(clump + 8, false) : 0;
  if (!link || link === clump + 8) return 0;
  const geometry = Memory.ReadU32(link - 0x40 + 0x18, false);
  return geometry ? Memory.ReadU32(geometry + 0x14, false) : 0;
}

function keepMySkin() {
  if (++meSkinTick % 30 !== 0) return;
  try {
    if (typeof Fs === "undefined" || !Fs.DoesFileExist(ME_SKIN_FILE)) return;
    const ped = getPlayerChar();
    if (!ped || callMethod(ped, ["isInAnyCar", "IsInAnyCar"])) return;
    const player = new Player(0);
    meSkinCalm = player.isControlOn() && !Camera.GetFadingStatus() ? meSkinCalm + 1 : 0;
    if (meSkinCalm < ME_SKIN_CALM_CHECKS) return;
    if (ped.isModel(ME_SKIN_MODEL)) {
      // Unknown size with the skin on: this script was reloaded, so start from a clean slot.
      if (meSkinVertices && skinSlotVertices() === meSkinVertices) return;
      if (meSkinRepairs >= ME_SKIN_MAX_REPAIRS) return;
      meSkinRepairs += 1;
      note("player skin slot holds another body; loading the skin again (" + meSkinRepairs + ")");
      player.setModel(0);
      player.buildModel();
      Streaming.UnloadSpecialCharacter(ME_SKIN_SLOT);
      meSkinRequested = false;
      meSkinClearSlot = true;
      meSkinVertices = 0;
      return;
    }
    if (meSkinClearSlot) {
      // The slot keeps its overwritten body until it is emptied; only when nobody wears it.
      if (Memory.ReadU16(skinModelInfo() + 8, false) !== 0) return;
      if (skinSlotVertices()) Memory.CallFunction(STREAMING_REMOVE_MODEL, 1, 1, ME_SKIN_MODEL);
      meSkinClearSlot = false;
      return;
    }
    if (!meSkinRequested) {
      Streaming.LoadSpecialCharacter(ME_SKIN_SLOT, "torino");
      meSkinRequested = true;
      note("loading player skin projai_me");
      return;
    }
    if (!Streaming.HasSpecialCharacterLoaded(ME_SKIN_SLOT)) return;
    meSkinVertices = skinSlotVertices();
    if (!meSkinVertices) return;
    player.setModel(ME_SKIN_MODEL);
    note("player skin set to projai_me (" + meSkinVertices + " vertices)");
  } catch (e) { failOnce("meSkin", e); }
}

function keepDashCam() {
  if (!DASH_CAM || !trainingViewOn || tickCounter % DASH_CAM_CHECK_TICKS !== 0) return;
  try {
    if (typeof Camera === "undefined" || typeof Camera.AttachToVehicle !== "function") return;
    // (Camera.GetCurrentMode throws in this build: re-attach on spawn / reset only.)
    if (!dashCamStale) return;
    const ped = getPlayerChar();
    const car = ped ? callMethod(ped, ["getCarIsUsing", "GetCarIsUsing"]) : null;
    if (!car) return;
    const cam = dashCamOffsets();
    Camera.AttachToVehicle(car, cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], 0.0, 2);
    dashCamStale = false;
    if (!dashCamNoted || cam !== lastDashCam) {
      dashCamNoted = true;
      note((cam === ROBOT_CAM ? "robot" : "dash") + " camera attached");
    }
    lastDashCam = cam;
  } catch (e) {
    failOnce("dash-cam", e);
  }
}

function setTrainingView(on) {
  if (on === trainingViewOn) return;
  trainingViewOn = on;
  try {
    if (typeof Hud !== "undefined") {
      if (typeof Hud.Display === "function") Hud.Display(!on);
      if (typeof Hud.DisplayRadar === "function") Hud.DisplayRadar(!on);
    }
    if (typeof Camera !== "undefined") {
      if (on && CAMERA_TWEAK && typeof Camera.SetVehicleTweak === "function") {
        Camera.SetVehicleTweak(SPAWN_VEHICLE_MODEL, CAMERA_TWEAK[0], CAMERA_TWEAK[1], CAMERA_TWEAK[2]);
      } else if (!on && typeof Camera.ResetVehicleTweak === "function") {
        Camera.ResetVehicleTweak();
      }
      if (DASH_CAM && !on && typeof Camera.RestoreJumpcut === "function") {
        Camera.RestoreJumpcut();
        dashCamNoted = false;
      }
    }
    note("training view " + (on ? "on" : "off") + (on && CAMERA_TWEAK ? " camera tweak " + CAMERA_TWEAK.join(",") : "")
         + (on && DASH_CAM ? " dash camera" : ""));
  } catch (e) {
    failOnce("training-view", e);
  }
}

function controlTick() {
  tickCounter += 1;
  if (tickCounter % 5 === 0) {
    protectVehicleAndAccelerate();
  }
  handleAutopilotCommand();
  keepMySkin();
  if (address === null || padFailed()) return;
  try {
    const enable = readU8(0);
    if (enable !== 1) {
      releaseAll();
      setTrainingView(false);
      writeU8(1, STATUS_RELEASED);
      return;
    }
    setTrainingView(true);
    keepDashCam();

    const heartbeat = readU32(8);
    if (heartbeat !== lastHeartbeat) {
      lastHeartbeat = heartbeat;
      staleTicks = 0;
      deadmanNoted = false;
    } else {
      staleTicks += 1;
    }
    if (staleTicks > DEAD_MAN_TICKS) {
      releaseAll();
      writeU8(1, STATUS_DEADMAN);
      if (!deadmanNoted) {
        deadmanNoted = true;
        note("dead-man: no heartbeat for " + DEAD_MAN_TICKS + " ticks; keys released");
      }
      return;
    }

    // Training reshuffle: while control (or autopilot) is armed, the player must
    // always be in a car. Ambient traffic was removed, so nothing else provides
    // one; spawn at the nearest road node when on foot.
    if (tickCounter % SPAWN_RECHECK_TICKS === 0) {
      ensurePlayerInVehicle();
    }

    const seq = readU32(4);
    let throttle = readF32(12);
    let steer = readF32(16);
    if (throttle > 1) throttle = 1; if (throttle < -1) throttle = -1;
    if (steer > 1) steer = 1; if (steer < -1) steer = -1;

    // Keys are on/off, so a partial value is applied as a duty cycle: the key
    // is held for round(|value| * PULSE_TICKS) of every PULSE_TICKS ticks.
    // Holding the key for any value >= 0.1 made 0.35 and 0.65 throttle (and
    // every steering amount) identical in the game.
    const target = {
      pedal: throttle >= THROTTLE_ON ? (keyPulseOn(throttle) ? keys.gas : null)
           : throttle <= -THROTTLE_ON ? (keyPulseOn(throttle) ? keys.brake : null)
           : null,
      steer: steer >= THROTTLE_ON ? (keyPulseOn(steer) ? keys.right : null)
           : steer <= -THROTTLE_ON ? (keyPulseOn(steer) ? keys.left : null)
           : null,
    };
    const changed = applyKeys(target);
    if (padFailed()) {
      releaseAll();
      writeU8(0, 0);
      writeU8(1, STATUS_RELEASED);
      return;
    }
    if (changed && tickCounter % 50 === 1) {
      note("keys: pedal=" + (target.pedal === keys.gas ? "gas" : target.pedal === keys.brake ? "brake" : "-")
           + " steer=" + (target.steer === keys.left ? "left" : target.steer === keys.right ? "right" : "-"));
    }

    if (tickCounter % 5 === 0) {
      protectVehicleAndAccelerate();
    }

    writeU32(20, seq);
    const ackNowMs = (typeof Date !== "undefined" && typeof Date.now === "function")
      ? (Date.now() % 0xFFFFFFFF)
      : (tickCounter * CONTROL_TICK_MS);
    controlTimestamp = tickCounter;  // record tick when command was applied
    writeU32(24, Math.floor(ackNowMs)); // offset 24..27: ack timestamp ms
    writeU32(28, tickCounter);          // offset 28..31: ack game tick
    writeU8(1, STATUS_APPLIED);
  } catch (error) {
    // An unexpected failure anywhere in the loop must not leave the agent's
    // foot on the gas: release first, report second.
    releaseAll();
    writeU8(1, STATUS_RELEASED);
    failOnce("controlTick", error);
  }
}

// --- startup ----------------------------------------------------------------

let hostName = "unresolved";
try {
  hostName = (typeof HOST === "undefined") ? "undefined" : String(HOST);
} catch (error) {
  hostName = "error:" + describeError(error);
}
note("control script loaded; host=" + hostName);

// Protect vehicle and player from interruptions during RL training:
// - Vehicle lock: 020A / Car.LockDoors => 2 (CARLOCK_LOCKED)
// - Drag-out immunity: 039E / Char.SetCantBeDraggedOut(true)
// - Knock-off-bike immunity: 08C6 / Char.SetCanBeKnockedOffBike(false)
// - Car proofs: 02AC / Car.SetProofs(bullet, fire, explosion, collision, melee)
// - Car can be damaged: 03F5 / Car.SetCanBeDamaged(false)
// - Car fix & health: 0A30 / Car.Fix() + 0224 / Car.SetHealth(1000.0)
// - Wanted level: 01F0 / Game.SetMaxWantedLevel(0) + 0110 / Player.ClearWantedLevel()
// - Game clock multiplier: 0x00B7CB64 (Game timer scale)
//
// Training-respawn: with all ambient traffic removed there is no car left for
// the player to enter, so while control is enabled and the player is on foot
// this script spawns a vehicle DIRECTLY on the nearest car path node (03D3) and
// warps the player into the driver seat (036A). Nothing requires the spawn to
// happen at launch: the very first enable=1 tick warps CJ into a car, and any
// later on-foot situation self-repairs (rate-limited retries).
let protectLogged = false;
let autopilotLogged = false;
let stuckAnchor = null;
let stuckTicks = 0;
const STUCK_TIMEOUT_TICKS = 1500;     // 15 seconds: check runs twice every 100ms
const STUCK_DIST_SQ_THRESHOLD = 16.0; // 4.0 meters squared progress threshold

// Velocity-based collision detection: since car is invincible (SetProofs + SetCanBeDamaged(false)),
// health never drops, so we detect collisions by sudden speed loss (deceleration beyond braking).
// Car.getSpeed (02E3) is metres per second. The check runs every ~100 ms; full
// braking sheds under 1 m/s in that time, so a loss of more than 3 m/s (~3 g)
// is an impact. (An earlier version scaled m/s by 180 and flagged any 0.044 m/s
// loss, so coasting or a car settling after a spawn counted as a crash.)
// The flag is written to scratch byte 2, which Python reads via barrier_hit().
let lastSpeed = 0.0;
const COLLISION_SPEED_DROP = 3.0;   // m/s lost between two checks
// GTA's brakes are much stronger than assumed above: a hard brake from 12 m/s
// sheds ~1.5 m/s per 50 ms (2026-11-23 log, nothing within 40 m ahead), so every
// brake before a bend was reported as an impact. Within BRAKE_GRACE_TICKS of a
// brake command an impact must shed more than COLLISION_SPEED_DROP_BRAKING.
const COLLISION_SPEED_DROP_BRAKING = 6.0;
const BRAKE_GRACE_TICKS = 25;       // ~0.5 s of 20 ms control ticks
let lastBrakeTick = -100000;
const COLLISION_MIN_SPEED = 2.0;    // m/s; slower cars cannot crash hard enough to matter
// A teleported car settles on its suspension for a moment; ignore that.
const RESET_COLLISION_GRACE_TICKS = 50;  // ~1 s of 20 ms control ticks
let collisionGraceUntilTick = 0;

function resetCarToNearestRoad(car) {
  try {
    if (!car) return;
    let coords = null;
    try {
      if (typeof car.getCoordinates === "function") coords = car.getCoordinates();
      else if (typeof car.GetCoordinates === "function") coords = car.GetCoordinates();
    } catch (e) {}

    if (!coords || typeof coords.x !== "number") return;

    let node = null;
    if (typeof Path !== "undefined") {
      try {
        if (typeof Path.GetClosestCarNodeWithHeading === "function") {
          node = Path.GetClosestCarNodeWithHeading(coords.x, coords.y, coords.z);
        } else if (typeof Path.getClosestCarNodeWithHeading === "function") {
          node = Path.getClosestCarNodeWithHeading(coords.x, coords.y, coords.z);
        }
      } catch (e) {}
    }

    if (node && typeof node.nodeX === "number" && !isNaN(node.nodeX)) {
      let groundZ = (typeof node.nodeZ === 'number' && !isNaN(node.nodeZ)) ? node.nodeZ : coords.z;
      try {
        if (typeof World !== 'undefined' && typeof World.FindGroundZFor3DCoord === 'function') {
          const gz = World.FindGroundZFor3DCoord(node.nodeX, node.nodeY, groundZ + 10.0);
          if (typeof gz === 'number' && !isNaN(gz) && gz > -100.0) groundZ = gz;
        }
      } catch (e) {}
      const targetZ = groundZ + 1.2;
      const targetHeading = (typeof node.angle === "number" && !isNaN(node.angle)) ? ((node.angle % 360 + 360) % 360) : 0.0;

      callMethod(car, ["SetCoordinates", "setCoordinates"], node.nodeX, node.nodeY, targetZ);
      callMethod(car, ["SetHeading", "setHeading"], targetHeading);
      callMethod(car, ["SetForwardSpeed", "setForwardSpeed"], 0.0);
      callMethod(car, ["Fix", "fix"]);
      callMethod(car, ["SetHealth", "setHealth"], 1000.0);
      callMethod(car, ["SetEngineOn", "setEngineOn", "cleoSetEngineOn"], true);
      try {
        const ped = resolvePlayer();
        if (ped) {
          callMethod(ped, ["ClearTasksImmediately", "clearTasksImmediately"]);
          callMethod(ped, ["WarpIntoCar", "warpIntoCar"], car);
        }
      } catch (e) {}

      note("Stuck for >60s: reset car to nearest road node at (" + Math.round(node.nodeX) + ", " + Math.round(node.nodeY) + ", " + Math.round(targetZ) + ") facing " + Math.round(targetHeading) + " deg");

      if (autopilotActive) {
        refreshAutopilotTask(car);
      }
    }
  } catch (err) {
    note("resetCarToNearestRoad error: " + describeError(err));
  }
}

function checkStuckAndReset(car) {
  try {
    let isAiActive = autopilotActive;
    try {
      if (address !== null && (readU8(0) === 1 || readU8(3) !== 0)) isAiActive = true;
    } catch (e) {}
    if (!isAiActive) {
      stuckAnchor = null;
      stuckTicks = 0;
      return;
    }

    let coords = null;
    try {
      if (typeof car.getCoordinates === "function") coords = car.getCoordinates();
      else if (typeof car.GetCoordinates === "function") coords = car.GetCoordinates();
    } catch (e) {}

    if (!coords || typeof coords.x !== "number") return;

    // Velocity-based collision detection (invincible car cannot use health)
    try {
      let currentSpeed = 0.0;
      try {
        if (typeof car.getSpeed === "function") currentSpeed = car.getSpeed();
        else if (typeof car.GetSpeed === "function") currentSpeed = car.GetSpeed();
      } catch (eS) {}

      // Read current throttle from scratch block to know if braking
      let curThrottle = 0.0;
      try { if (address !== null) curThrottle = readF32(12); } catch (eT) {}

      // Detect collision: speed dropped sharply without braking. The flag is
      // latched: Python clears it after reading, because a flag cleared on the
      // next 50 ms check is usually gone before an 80 ms RL step reads it.
      const speedDrop = lastSpeed - currentSpeed;
      if (curThrottle < 0.0) lastBrakeTick = tickCounter;
      const dropLimit = (tickCounter - lastBrakeTick < BRAKE_GRACE_TICKS)
        ? COLLISION_SPEED_DROP_BRAKING : COLLISION_SPEED_DROP;
      if (speedDrop > dropLimit && lastSpeed > COLLISION_MIN_SPEED
          && tickCounter >= collisionGraceUntilTick) {
        if (address !== null) writeU8(2, 1);
      }
      lastSpeed = currentSpeed;
    } catch (eCol) {}

    // Under RL control Python owns episode boundaries (off-road, stuck, crash),
    // so a game-side teleport here would erase the very events being learned.
    const rlControl = address !== null && readU8(0) === 1 && !autopilotActive;
    if (rlControl) {
      stuckAnchor = null;
      stuckTicks = 0;
      return;
    }

    try {
      let offRoad = false;
      // 1. Water check
      if (typeof car.isInWater === "function" && car.isInWater()) {
        offRoad = true;
      }
      // 2. Collision / Damage check: reset on collision like procedural training
      if (!offRoad) {
        try {
          if (typeof car.getHealth === "function" && car.getHealth() < 995.0) {
            offRoad = true;
          }
        } catch (eH) {}
      }
      // 3. Ground surface material check: Tarmac=1, TarmacFucked=2, TarmacReallyfucked=3, Pavement=4, PavementFucked=5, Concrete=7, PaintedGround=8
      if (!offRoad) {
        try {
          if (typeof car.getCollisionSurface === "function") {
            const surf = car.getCollisionSurface();
            // Surfaces 9-25: grass/flowerbed/sand/mud/gravel. If on grass or dirt, teleport back!
            if (surf >= 9 && surf <= 33) {
              offRoad = true;
            }
          }
        } catch (eS) {}
      }
      // 4. Path node corridor check (4.5m)
      if (!offRoad && typeof Path !== "undefined" && typeof Path.GetClosestCarNodeWithHeading === "function") {
        try {
          const rNode = Path.GetClosestCarNodeWithHeading(coords.x, coords.y, coords.z);
          if (rNode && typeof rNode.nodeX === "number") {
            const angleRad = (num(rNode.angle) * Math.PI) / 180;
            const dirX = Math.sin(angleRad), dirY = Math.cos(angleRad);
            const dx = coords.x - num(rNode.nodeX);
            const dy = coords.y - num(rNode.nodeY);
            const distFromNode = Math.sqrt(dx * dx + dy * dy);
            const leftDist = Math.abs(dx * -dirY + dy * dirX);
            if (leftDist > 4.5 || distFromNode > 15.0) {
              offRoad = true;
            }
          }
        } catch (errNode) {}
      }
      if (offRoad) {
        if (address !== null) {
          writeU8(1, 2);
          writeU8(2, 1);
        }
        resetCarToNearestRoad(car);
        stuckAnchor = null;
        stuckTicks = 0;
        return;
      }
    } catch (e) {}

    if (!stuckAnchor) {
      stuckAnchor = { x: coords.x, y: coords.y, z: coords.z };
      stuckTicks = 0;
      return;
    }

    const dx = coords.x - stuckAnchor.x;
    const dy = coords.y - stuckAnchor.y;
    const distSq = dx * dx + dy * dy;

    if (distSq > STUCK_DIST_SQ_THRESHOLD) {
      stuckAnchor = { x: coords.x, y: coords.y, z: coords.z };
      stuckTicks = 0;
    } else {
      stuckTicks += 5;
      if (stuckTicks >= STUCK_TIMEOUT_TICKS) {
        try {
          if (address !== null) {
            writeU8(1, 2);
            writeU8(2, 1);
          }
        } catch (e) {}
        resetCarToNearestRoad(car);
        stuckAnchor = null;
        stuckTicks = 0;
      }
    }
  } catch (e) {}
}


// Returns the callee's return value so callers can trust it (e.g. ped.isInAnyCar(),
// ped.getCarIsUsing()). A callee that returns undefined is nevertheless reported
// as truthy ("the call succeeded") so void methods keep working. A throw falls
// through to the next alias, and a missing object/method returns null.
function callMethod(obj, methods, ...args) {
  if (!obj) return null;
  for (const m of methods) {
    if (typeof obj[m] === "function") {
      try {
        const result = obj[m](...args);
        return result === undefined ? true : result;
      } catch (e) {
        // continue trying next alias
      }
    }
  }
  return null;
}

const KEY_TOGGLE_AUTOPILOT = 74;   // retired: autopilot is now command-driven
let autopilotActive = false;
let autopilotSpawnPending = false;
let spawnedDriver = null;

// Autopilot is driven over the same scratch block as actions: Python writes a
// one-shot command to byte 3 (1 = enable, 2 = disable) and this script applies
// it and resets the byte. This replaced the J hotkey, which never worked because
// the car-level driving APIs it called do not exist in this CLEO Redux install.
// ~43 km/h: the expert for behaviour cloning should drive near the RL target
// speed (14 m/s on straights, 7 m/s before bends), not at 80 km/h.
const AUTOPILOT_SPEED = 12.0;
const DRIVING_MODE_STOP_FOR_CARS = 0; // normal traffic AI: stays in lane, stops at reds
const AP_MODE_OFF = 0;
const AP_MODE_ENABLE = 1;
const AP_MODE_DISABLE = 2;
const CMD_RESET_SCENARIO_BASE = 10;

// Mirror of src/gta_sa/scenarios.py: (x, y) is the first waypoint and (nx, ny)
// the second, so the spawn faces along the route Python scores.
const SCENARIOS = [
  { id: 0, name: "grove_street_corridor", x: 2473.5, y: -1658.8, z: 12.2, heading: 90.0, nx: 2460.5, ny: -1658.8 },
  { id: 1, name: "commerce_avenue", x: 1499.5, y: -1592.1, z: 12.4, heading: 90.0, nx: 1479.5, ny: -1592.1 },
  { id: 2, name: "east_beach_freeway", x: 2212.4, y: -1384.2, z: 22.8, heading: 90.0, nx: 2182.4, ny: -1384.2 },
  // Held-out evaluation routes (src/gta_sa/scenarios.py HELDOUT_SCENARIO_IDS)
  { id: 3, name: "heldout_straight_ns", x: 369.6, y: -1662.9, z: 31.6, heading: 180.2, nx: 369.7, ny: -1672.9 },
  { id: 4, name: "heldout_straight_ew", x: 2521.5, y: -1047.6, z: 68.2, heading: 270.0, nx: 2531.5, ny: -1047.6 },
  { id: 5, name: "heldout_bends", x: 1863.9, y: -1015.0, z: 35.0, heading: 260.9, nx: 1873.7, ny: -1016.6 },
  { id: 6, name: "heldout_corner", x: 2484.5, y: -2572.2, z: 12.4, heading: 180.0, nx: 2484.5, ny: -2582.2 },
  // Generated training routes (src/gta_sa/scenarios.py)
  { id: 7, name: "train_straight_1", x: 1058.4, y: -1154.8, z: 22.6, heading: 180.0, nx: 1058.4, ny: -1164.8 },
  { id: 8, name: "train_straight_2", x: 2687.1, y: -1932.1, z: 12.4, heading: 90.0, nx: 2677.1, ny: -1932.1 },
  { id: 9, name: "train_straight_3", x: 2112.6, y: -1676.4, z: 13.5, heading: 356.0, nx: 2113.3, ny: -1666.4 },
  { id: 10, name: "train_straight_4", x: 1346.0, y: -1280.8, z: 12.4, heading: 90.0, nx: 1336.0, ny: -1280.8 },
  { id: 11, name: "train_bends_1", x: 603.4, y: -1162.5, z: 44.8, heading: 131.3, nx: 595.9, ny: -1169.1 },
  { id: 12, name: "train_bends_2", x: 807.4, y: -1323.1, z: 12.1, heading: 265.4, nx: 817.3, ny: -1323.9 },
  { id: 13, name: "train_bends_3", x: 2310.0, y: -2056.8, z: 12.4, heading: 124.3, nx: 2301.8, ny: -2062.4 },
  { id: 14, name: "train_bends_4", x: 1691.9, y: -2625.8, z: 12.5, heading: 267.7, nx: 1701.9, ny: -2626.2 },
  { id: 15, name: "train_corner_1", x: 1913.0, y: -1340.8, z: 12.4, heading: 90.0, nx: 1903.0, ny: -1340.8 },
  { id: 16, name: "train_corner_2", x: 289.4, y: -1250.2, z: 72.9, heading: 254.7, nx: 298.9, ny: -1252.8 },
  { id: 17, name: "train_corner_3", x: 1826.2, y: -1932.1, z: 12.2, heading: 269.4, nx: 1836.2, ny: -1932.2 },
  { id: 18, name: "train_corner_4", x: 2081.2, y: -1928.1, z: 12.2, heading: 148.0, nx: 2079.2, ny: -1931.3 },
];
// Half the game's 5.4 m lane width (gta_sa.exe 0x434900); matches
// RIGHT_LANE_CENTRE_M in src/gta_sa/env.py. Scenario routes are two-way roads.
const RIGHT_LANE_OFFSET_M = 2.7;

function carForward(car) {
  const fx = callMethod(car, ["getForwardX", "GetForwardX"]);
  const fy = callMethod(car, ["getForwardY", "GetForwardY"]);
  if (typeof fx !== "number" || typeof fy !== "number" || !isFinite(fx) || !isFinite(fy)) return null;
  const len = Math.sqrt(fx * fx + fy * fy);
  return len > 0.1 ? { x: fx / len, y: fy / len } : null;
}

function getPlayerChar() {
  if (typeof Player === "undefined") return null;
  try {
    const p0 = new Player(0);
    if (p0 && typeof p0.getChar === "function") return p0.getChar();
  } catch (e) {}
  try {
    if (typeof Player.GetChar === "function") return Player.GetChar(0);
  } catch (e) {}
  try {
    if (typeof Char !== "undefined" && typeof Char.fromPlayer === "function") return Char.fromPlayer(0);
  } catch (e) {}
  return null;
}

function enableAutopilot() {
  let ped = getPlayerChar();
  let inCar = ped ? !!callMethod(ped, ["isInAnyCar", "IsInAnyCar"]) : false;
  if (!ped || !inCar) {
    // The training loop can receive autopilot-on while CJ is on foot. Reuse
    // the existing road-node spawn path instead of dropping the command; the
    // passenger seat leaves the driver seat free for the NPC driver.
    ensurePlayerInVehicle({ passenger: true });
    ped = getPlayerChar();
    inCar = ped ? !!callMethod(ped, ["isInAnyCar", "IsInAnyCar"]) : false;
    if (!ped || !inCar) {
      note("autopilot: player not in a vehicle and spawn failed");
      return;
    }
    // Let CLEO finish the warp before creating the NPC or assigning its task.
    autopilotSpawnPending = true;
    note("autopilot: vehicle spawned; waiting one tick before NPC driver setup");
    return;
  }
  const car = callMethod(ped, ["getCarIsUsing", "GetCarIsUsing"]);
  if (!car) {
    note("autopilot: vehicle handle unavailable; command ignored");
    return;
  }
  if (!spawnedDriver) {
    if (typeof Char === "undefined" || typeof Char.CreateRandomAsDriver !== "function") {
      note("autopilot UNAVAILABLE: Char.CreateRandomAsDriver missing");
      return;
    }
    // If autopilot-on arrived while the player already sits in the driver seat
    // (e.g. a running train_rl session), yield the driver seat to the NPC: the
    // seat conflict would otherwise eject one of the two from the car.
    const yieldWarped = callMethod(
      ped,
      ["warpIntoCarAsPassenger", "WarpIntoCarAsPassenger"],
      car
    );
    if (yieldWarped) {
      note("autopilot: player yielded driver seat to NPC driver");
    }
    try {
      spawnedDriver = Char.CreateRandomAsDriver(car);
    } catch (e) {
      note("autopilot: driver spawn failed: " + describeError(e));
      return;
    }
  }
  refreshAutopilotTask(car);
}

function refreshAutopilotTask(car) {
  if (!autopilotActive && !spawnedDriver) return;
  if (!car) {
    const ped = getPlayerChar();
    car = ped ? callMethod(ped, ["getCarIsUsing", "GetCarIsUsing"]) : null;
  }
  if (!car) return;
  if (typeof Task === "undefined" || typeof Task.CarDriveWander !== "function") {
    note("autopilot UNAVAILABLE: Task.CarDriveWander missing");
    return;
  }
  try {
    Task.CarDriveWander(spawnedDriver, car, AUTOPILOT_SPEED, DRIVING_MODE_STOP_FOR_CARS);
    if (!autopilotActive) {
      autopilotActive = true;
      controlEvent({ version: 1, event: "autopilot", state: "on" });
      note("Autopilot ON: AI driver cruising at " + AUTOPILOT_SPEED + " m/s");
    }
  } catch (e) {
    note("autopilot: task assign failed: " + describeError(e));
  }
}

function disableAutopilot() {
  autopilotActive = false;
  autopilotSpawnPending = false;
  if (spawnedDriver) {
    try {
      if (typeof spawnedDriver.clearTasks === "function") spawnedDriver.clearTasks();
    } catch (e) {}
    try {
      if (typeof spawnedDriver.delete === "function") spawnedDriver.delete();
    } catch (e) {}
    spawnedDriver = null;
  }
  controlEvent({ version: 1, event: "autopilot", state: "off" });
  note("Autopilot OFF: player control restored");
}

// The one car training uses. Unlike cachedCar (cleared whenever the player is on
// foot), this survives the player leaving or falling out of it, so resets and
// respawns move it back instead of creating another car and leaving it behind.
let trainingCar = null;
// After a reset, confirm a few ticks later (once the game has applied the
// heading) that the car really faces along the route.
let pendingHeadingCheck = null;
const HEADING_CHECK_TICKS = 3;
// Scenario z is the road surface from NODES*.DAT; a ground probe that disagrees
// by more than this hit something else (unloaded area, bridge, building).
const GROUND_Z_TOLERANCE_M = 3.0;

function carExists(car) {
  if (!car) return false;
  try {
    if (typeof Car !== "undefined" && typeof Car.DoesExist === "function") return !!Car.DoesExist(car);
  } catch (e) {}
  try {
    const c = callMethod(car, ["getCoordinates", "GetCoordinates"]);
    return !!(c && typeof c.x === "number");
  } catch (e) {
    return false;
  }
}

// Start pose from the route itself: scenario (x, y) and (nx, ny) are consecutive
// road-graph nodes. GTA headings run counter-clockwise from north, so forward is
// (-sin h, cos h) and the heading of direction (dx, dy) is atan2(-dx, dy).
function routePose(scenario) {
  const dx = scenario.nx - scenario.x;
  const dy = scenario.ny - scenario.y;
  const len = Math.sqrt(dx * dx + dy * dy) || 1;
  const heading = ((Math.atan2(-dx, dy) * 180 / Math.PI) % 360 + 360) % 360;
  return {
    x: scenario.x + RIGHT_LANE_OFFSET_M * (dy / len),
    y: scenario.y - RIGHT_LANE_OFFSET_M * (dx / len),
    dirX: dx / len,
    dirY: dy / len,
    heading: heading,
  };
}

// A teleport to an area whose collision is not streamed in drops the car through
// the world until the ground loads; request it first.
function loadSceneAt(x, y, z) {
  if (typeof Streaming === "undefined") return;
  callMethod(Streaming, ["RequestCollision", "requestCollision"], x, y);
  callMethod(Streaming, ["LoadScene", "loadScene"], x, y, z);
}

function spawnZFor(x, y, roadZ) {
  try {
    if (typeof World !== "undefined" && typeof World.GetGroundZFor3DCoord === "function") {
      const gz = World.GetGroundZFor3DCoord(x, y, roadZ + 2.0);
      if (typeof gz === "number" && isFinite(gz) && Math.abs(gz - roadZ) <= GROUND_Z_TOLERANCE_M) {
        return gz + 1.0;
      }
    }
  } catch (e) {}
  return roadZ + 1.0;
}

function verifyResetHeading() {
  if (!pendingHeadingCheck) return;
  pendingHeadingCheck.ticks -= 1;
  if (pendingHeadingCheck.ticks > 0) return;
  const check = pendingHeadingCheck;
  pendingHeadingCheck = null;
  const fwd = carForward(check.car);
  if (!fwd) return;
  const along = fwd.x * check.dirX + fwd.y * check.dirY;
  if (along < 0.7) {
    const fixed = (check.heading + 180.0) % 360.0;
    if (along < -0.7) callMethod(check.car, ["SetHeading", "setHeading"], fixed);
    note("reset heading check: forward (" + fwd.x.toFixed(2) + ", " + fwd.y.toFixed(2)
         + ") vs route (" + check.dirX.toFixed(2) + ", " + check.dirY.toFixed(2) + ")"
         + (along < -0.7 ? "; turned the car around to " + Math.round(fixed) : "; not aligned"));
  }
}

function vehicleModel(car) {
  try {
    const m = callMethod(car, ["getModel", "GetModel"]);
    return typeof m === "number" ? m : null;
  } catch (e) {
    return null;
  }
}

// True for the training car model, or when the model can't be read (keep old behaviour).
function isTrainingModel(car) {
  if (!carExists(car)) return false;
  const m = vehicleModel(car);
  return m === null || m === SPAWN_VEHICLE_MODEL;
}

function resetVehicleToScenario(scenario) {
  try {
    releaseAll();
    const ped = getPlayerChar();
    if (!ped) return;

    let inCar = false;
    try {
      if (typeof ped.isInAnyCar === "function") inCar = !!ped.isInAnyCar();
      else if (typeof ped.IsInAnyCar === "function") inCar = !!ped.IsInAnyCar();
    } catch (e) {}

    let car = inCar ? callMethod(ped, ["getCarIsUsing", "GetCarIsUsing"]) : null;
    // Train only in the training car (2026-11-29: a whole session ran on CJ's BMX
    // because the reset reused whatever he sat in). Any other vehicle is left behind.
    if (car && !isTrainingModel(car)) {
      note("player is in a non-training vehicle (model " + vehicleModel(car) + "): leaving it for the training car");
      try {
        const c = callMethod(ped, ["getCoordinates", "GetCoordinates"]);
        callMethod(ped, ["warpFromCarToCoord", "WarpFromCarToCoord"], c.x + 2.0, c.y + 2.0, c.z + 1.0);
      } catch (eOut) {
        failOnce("warpFromCarToCoord", eOut);
        return;
      }
      inCar = false;
      car = null;
    }
    if (trainingCar && !isTrainingModel(trainingCar)) trainingCar = null;
    if (cachedCar && !isTrainingModel(cachedCar)) cachedCar = null;
    if (!car && carExists(trainingCar)) car = trainingCar;
    if (!car && carExists(cachedCar)) car = cachedCar;

    const pose = routePose(scenario);
    const spawnX = pose.x;
    const spawnY = pose.y;
    const spawnHeading = pose.heading;
    loadSceneAt(spawnX, spawnY, scenario.z);
    const spawnZ = spawnZFor(spawnX, spawnY, scenario.z);

    if (!car) {
      spawnTrainingVehicle({
        spawnX: spawnX,
        spawnY: spawnY,
        spawnZ: spawnZ - 1.0,
        spawnHeading: spawnHeading,
      });
      car = trainingCar;
    }

    if (car) {
      callMethod(car, ["SetCoordinates", "setCoordinates"], spawnX, spawnY, spawnZ);
      callMethod(car, ["SetHeading", "setHeading"], spawnHeading);
      callMethod(car, ["SetForwardSpeed", "setForwardSpeed"], 0.0);
      callMethod(car, ["Fix", "fix"]);
      callMethod(car, ["SetHealth", "setHealth"], 1000.0);
      callMethod(car, ["SetEngineOn", "setEngineOn", "cleoSetEngineOn"], true);
      cachedCar = car;
      trainingCar = car;
      pendingHeadingCheck = {
        car: car, dirX: pose.dirX, dirY: pose.dirY, heading: spawnHeading, ticks: HEADING_CHECK_TICKS,
      };

      // Only warp if on foot. NEVER ClearTasksImmediately on an in-car ped (causes crash)
      if (!inCar) {
        callMethod(ped, ["WarpIntoCar", "warpIntoCar"], car);
      }
    }

    // The teleport zeroes speed; without this the collision detector reads it
    // as a crash and the new episode starts already terminated.
    lastSpeed = 0.0;
    collisionGraceUntilTick = tickCounter + RESET_COLLISION_GRACE_TICKS;
    stuckAnchor = null;
    stuckTicks = 0;
    if (address !== null) writeU8(2, 0);
    dashCamStale = true;
    setDaylight();

    controlEvent({
      version: 1,
      event: "reset_scenario",
      scenario: scenario.id,
      name: scenario.name,
      x: spawnX,
      y: spawnY,
      z: spawnZ,
      heading: spawnHeading,
    });
    note("Reset vehicle to scenario " + scenario.id + " in the right lane at (" + Math.round(spawnX) + ", "
         + Math.round(spawnY) + ", " + Math.round(spawnZ) + ") heading " + Math.round(spawnHeading));
  } catch (err) {
    failOnce("resetVehicleToScenario", err);
  }
}

function handleAutopilotCommand() {
  if (address === null || padFailed()) return;
  verifyResetHeading();
  try {
    if (autopilotSpawnPending) {
      const ped = getPlayerChar();
      const ready = ped && !!callMethod(ped, ["isInAnyCar", "IsInAnyCar"]);
      if (ready) {
        autopilotSpawnPending = false;
        enableAutopilot();
      }
    }
    const mode = readU8(3);
    if (mode === AP_MODE_ENABLE) {
      writeU8(3, AP_MODE_OFF);
      if (!autopilotActive) enableAutopilot();
    } else if (mode === AP_MODE_DISABLE) {
      writeU8(3, AP_MODE_OFF);
      if (autopilotActive || spawnedDriver) disableAutopilot();
    } else if (mode === CMD_CUSTOM_SPAWN) {
      // Python's road-map spawn (src/gta_sa/light_spawns.py): same teleport as a
      // scenario reset, from a pose Python wrote into the block.
      const scenario = {
        id: 99, name: "light_spawn",
        x: readF32(SPAWN_OFFSET), y: readF32(SPAWN_OFFSET + 4), z: readF32(SPAWN_OFFSET + 8),
        nx: readF32(SPAWN_OFFSET + 12), ny: readF32(SPAWN_OFFSET + 16),
      };
      resetVehicleToScenario(scenario);
      writeU8(3, AP_MODE_OFF);
    } else if (mode >= CMD_RESET_SCENARIO_BASE) {
      const scIdx = mode - CMD_RESET_SCENARIO_BASE;
      const scenario = SCENARIOS[scIdx] || SCENARIOS[0];
      resetVehicleToScenario(scenario);
      writeU8(3, AP_MODE_OFF);
    } else if (autopilotActive && tickCounter % 100 === 0) {
      refreshAutopilotTask(); // re-issue the drive task every 10 s
    }
  } catch (e) {
    failOnce("autopilot", e);
    releaseAll();
    writeU8(1, STATUS_RELEASED);
  }
}

// With ambient traffic cleared there is no reachable car to steal, so the
// training launch path places the player in a spawn directly at the closest
// car path node (Path.GetClosestCarNodeWithHeading = 03D3).
function spawnTrainingVehicle(options) {
  // Default seat is the DRIVER seat: the RL env drives through pad keys, which
  // only steer the vehicle from the driver seat. The autopilot command path
  // requests the passenger seat so the NPC driver owns the driving task.
  const wantPassengerSeat = !!(options && options.passenger);
  try {
    const ped = getPlayerChar();
    if (!ped) {
      failOnce("player", "player ped handle unavailable");
      return false;
    }
    let coords = null;
    try {
      if (typeof ped.getCoordinates === "function") coords = ped.getCoordinates();
      else if (typeof ped.GetCoordinates === "function") coords = ped.GetCoordinates();
    } catch (e) {}
    if (!coords || typeof coords.x !== "number" || isNaN(coords.x)) {
      failOnce("player", "player position unavailable");
      return false;
    }

    let node = null;
    if (options && typeof options.spawnX === "number") {
      node = {
        nodeX: options.spawnX,
        nodeY: options.spawnY,
        nodeZ: options.spawnZ,
        angle: (typeof options.spawnHeading === "number") ? options.spawnHeading : 0.0,
      };
    } else {
    try {
      if (typeof Path === "undefined"
          || (typeof Path.GetClosestCarNodeWithHeading !== "function"
              && typeof Path.getClosestCarNodeWithHeading !== "function")) {
        failOnce("Path", "closest car node API unavailable in this host");
        return false;
      }
      // Check closest road nodes, prioritizing main roadways over small dead-ends/driveways
      for (let nth = 1; nth <= 4; nth += 1) {
        if (typeof Path.GetNthClosestCarNodeWithHeading === "function") {
          try {
            const candidate = Path.GetNthClosestCarNodeWithHeading(coords.x, coords.y, coords.z, nth);
            if (candidate && typeof candidate.x === "number") {
              node = { nodeX: candidate.x, nodeY: candidate.y, nodeZ: candidate.z, angle: candidate.heading };
              break;
            }
          } catch (eNth) {}
        }
      }
      if (!node) {
        if (typeof Path.GetClosestCarNodeWithHeading === "function") {
          node = Path.GetClosestCarNodeWithHeading(coords.x, coords.y, coords.z);
        } else {
          node = Path.getClosestCarNodeWithHeading(coords.x, coords.y, coords.z);
        }
      }
    } catch (error) {
      failOnce("Path", error);
      return false;
    }
    } // end else from custom spawn
    if (!node || typeof node.nodeX !== "number" || isNaN(node.nodeX)) {
      failOnce("Path", "no car path node returned for this position");
      return false;
    }

    let car = null;
    if (carExists(trainingCar)) {
      // Reuse the training car (e.g. after the player fell or was thrown out)
      // instead of creating a new one and leaving the old one on the road.
      car = trainingCar;
      callMethod(car, ["SetCoordinates", "setCoordinates"], node.nodeX, node.nodeY, node.nodeZ + 1.0);
    } else try {
      if (typeof Car === "undefined" || typeof Car.Create !== "function") {
        failOnce("Car.Create", "vehicle creation API unavailable in this host");
        return false;
      }
      if (typeof Streaming !== "undefined" && typeof Streaming.RequestModel === "function") {
        Streaming.RequestModel(SPAWN_VEHICLE_MODEL);
        if (typeof Streaming.LoadAllModelsNow === "function") {
          Streaming.LoadAllModelsNow(); // 038B: request 0247 synchronously
        }
      }
      if (typeof Streaming !== "undefined" && typeof Streaming.HasModelLoaded === "function") {
        if (!Streaming.HasModelLoaded(SPAWN_VEHICLE_MODEL)) {
          failOnce("Streaming", "model " + SPAWN_VEHICLE_MODEL + " not loaded yet");
          return false;
        }
      }
      car = Car.Create(SPAWN_VEHICLE_MODEL, node.nodeX, node.nodeY, node.nodeZ + 1.0);
    } catch (error) {
      failOnce("Car.Create", error);
      return false;
    }
    if (!car) {
      failOnce("Car.Create", "vehicle handle unavailable");
      return false;
    }
    trainingCar = car;

    const heading = (typeof node.angle === "number" && !isNaN(node.angle)) ? ((node.angle % 360 + 360) % 360) : 0.0;
    callMethod(car, ["SetHeading", "setHeading"], heading);
    callMethod(car, ["SetForwardSpeed", "setForwardSpeed"], 0.0);
    callMethod(car, ["Fix", "fix"]);

    let warped = null;
    if (wantPassengerSeat) {
      // Put CJ in the passenger seat so the NPC can own the driving task.
      // Fall back to the driver seat on hosts without the passenger API.
      warped = callMethod(
        ped,
        ["warpIntoCarAsPassenger", "WarpIntoCarAsPassenger"],
        car
      );
      if (!warped) {
        note("Char passenger warp unavailable; falling back to driver seat");
        warped = callMethod(ped, ["warpIntoCar", "WarpIntoCar"], car);
      }
    } else {
      warped = callMethod(ped, ["warpIntoCar", "WarpIntoCar"], car);
    }
    if (warped) {
      dashCamStale = true;
      setDaylight();
      controlEvent({
        version: 1, event: "spawn", model: SPAWN_VEHICLE_MODEL,
        x: Math.round(node.nodeX), y: Math.round(node.nodeY), z: Math.round(node.nodeZ),
      });      note("Spawned training vehicle id=" + SPAWN_VEHICLE_MODEL + " at nearest road node ("
           + Math.round(node.nodeX) + ", " + Math.round(node.nodeY) + ") heading "
           + Math.round(heading) + "; player warped into "
           + (wantPassengerSeat ? "passenger seat" : "driver seat"));
    } else {
      failOnce("Char.warpIntoCar", "036A warp failed; retry rate-limited");
    }
    return warped === true;
  } catch (error) {
    failOnce("spawnTrainingVehicle", error);
    return false;
  }
}

// Rate-limited wrapper: only spawn when control is enabled AND the player is on
// foot. Rechecks run every SPAWN_RECHECK_TICKS (1 s), a failed attempt keeps a
// SPAWN_RETRY_COOLDOWN_TICKS (20 s) count before trying again.
const SPAWN_RECHECK_TICKS = Number(externalConfig.SPAWN_RECHECK_TICKS || 10);
const SPAWN_RETRY_COOLDOWN_TICKS = 200;

function ensurePlayerInVehicle(options) {
  let inCar = false;
  try {
    const ped = getPlayerChar();
    if (!ped) {
      cachedCar = null;
      return;
    }
    try {
      if (typeof ped.isInAnyCar === "function") inCar = !!ped.isInAnyCar();
      else if (typeof ped.IsInAnyCar === "function") inCar = !!ped.IsInAnyCar();
    } catch (e) {}
  } catch (e) {}
  if (inCar) {
    spawnCooldownTicks = 0;
    return;
  }
  if (spawnCooldownTicks > 0) {
    spawnCooldownTicks -= SPAWN_RECHECK_TICKS;
    return;
  }
  spawnTrainingVehicle(options);
  spawnCooldownTicks = SPAWN_RETRY_COOLDOWN_TICKS;
}

const SPAWN_VEHICLE_MODEL = 402; // Buffalo: stable handling sedan for the GTA-style car physics sandbox
// Crash family #7 (2026-10-27, x4, identical fault offset 0x213a18 -> VA 0x613A18,
// FUN_00613a00): the ambient/population driver-ped association routine switches on
// police & emergency vehicle model ids and dereferences a vehicle pointer chain
// ((veh+0x14) -> +0x30) that can be partially populated while the game streams a
// special-model car at 1.0 density. Enabling ambient density (SetCar/PedDensity
// Multiplier 1.0) with this training sandbox running reproduced the native AV on
// every attempt and with NO script activity in the log; the 14:12 session that ran
// with density 0 trained cleanly. The sandbox therefore stays in the proven zero-
// density configuration and the restore block is gone — do not re-add ambient
// density while the training scripts control the player.
const CLEAR_AMBIENT_TRAFFIC = true;
let timeScaleArmed = false;

function protectVehicleAndAccelerate() {
  try {
    let ped = null;
    try {
      if (typeof Player !== "undefined") {
        ped = new Player(0).getChar();
      }
    } catch (e) {}

    if (!ped) {
      try {
        if (typeof Player !== "undefined" && typeof Player.GetChar === "function") {
          ped = Player.GetChar(0);
        } else if (typeof Char !== "undefined" && typeof Char.fromPlayer === "function") {
          ped = Char.fromPlayer(0);
        }
      } catch (e) {}
    }

    if (ped) {
      if (autopilotActive && tickCounter % 100 === 0) {
        refreshAutopilotTask();
      }
    }

    // Keep police wanted level at 0
    try {
      if (typeof Game !== "undefined") {
        callMethod(Game, ["SetMaxWantedLevel", "setMaxWantedLevel"], 0);
      }
      if (typeof Player !== "undefined") {
        const p0 = new Player(0);
        callMethod(p0, ["ClearWantedLevel", "clearWantedLevel"]);
      }
    } catch (e) {}

    // Cleared-traffic training sandbox (see CLEAR_AMBIENT_TRAFFIC): zero density
    // plus ClearArea around CJ. Density 1.0 was tried on 2026-10-27 and produced
    // native crash family #7 (fault offset 0x213a18) on four consecutive runs, so
    // the density-restore path is intentionally absent.
    try {
      if (typeof World !== "undefined") {
        callMethod(World, ["SetCarDensityMultiplier", "setCarDensityMultiplier"], 0.0);
        callMethod(World, ["SetPedDensityMultiplier", "setPedDensityMultiplier"], 0.0);
        if (ped) {
          let coords = null;
          try {
            if (typeof ped.getCoordinates === "function") coords = ped.getCoordinates();
            else if (typeof ped.GetCoordinates === "function") coords = ped.GetCoordinates();
          } catch (e) {}
          if (!autopilotActive && coords && typeof coords.x === "number") {
            callMethod(World, ["ClearArea", "clearArea"], coords.x, coords.y, coords.z, 250.0, true);
          }
        }
      }
    } catch (e) {}

    if (ped) {
      // Make CJ invincible (bullet, fire, explosion, collision, melee) & full health
      callMethod(ped, ["SetProofs", "setProofs"], true, true, true, true, true);
      callMethod(ped, ["SetHealth", "setHealth"], 1000);
      // 039E: Crucial opcode - completely forbids any ped or cop from opening the door or dragging CJ out
      callMethod(ped, ["SetCantBeDraggedOut", "setCantBeDraggedOut"], true);
      callMethod(ped, ["SetCanBeKnockedOffBike", "setCanBeKnockedOffBike"], false);

      let inCar = false;
      try {
        if (typeof ped.IsInAnyCar === "function") inCar = ped.IsInAnyCar();
        else if (typeof ped.isInAnyCar === "function") inCar = ped.isInAnyCar();
      } catch (e) {}

      if (inCar) {
        let car = null;
        try {
          if (typeof ped.GetCarIsUsing === "function") car = ped.GetCarIsUsing();
          else if (typeof ped.getCarIsUsing === "function") car = ped.getCarIsUsing();
        } catch (e) {}

        if (car) {
          cachedCar = car;
          // 020A: Lock doors (2 = CARLOCK_LOCKED)
          callMethod(car, ["LockDoors", "lockDoors"], 2);
          callMethod(car, ["SetDoorStatus", "setDoorStatus"], 2);

          // Total immunities: bullet, fire, explosion, collision, melee
          callMethod(car, ["SetProofs", "setProofs"], true, true, true, true, true);

          // Prevent all game engine damage calculations
          callMethod(car, ["SetCanBeDamaged", "setCanBeDamaged"], false);

          // Restore health and remove deformation
          callMethod(car, ["Fix", "fix"]);
          callMethod(car, ["SetHealth", "setHealth"], 1000.0);

          if (!protectLogged) {
            protectLogged = true;
            note("Vehicle & player protection successfully applied (locked, proofs, cant_be_dragged_out)");
          }

          checkStuckAndReset(car);
        }
      } else {
        cachedCar = null;
        stuckAnchor = null;
        stuckTicks = 0;
      }
    } else {
      cachedCar = null;
    }

    // Set game speed timer if memory access is enabled (1.5x simulation speed)
    // In GTA SA 1.0, 0x00B7CB64 controls CTimer::ms_fTimeScale (default 1.0).
    // 1.5x is the safest acceleration: perception (20 Hz) and control (50 Hz) stay
    // accurate, LiDAR clearance stays relevant, and fine steering still works.
    // writing it on foot / at the menu accelerates population and streaming timers
    // through paths that were never tested at 4x (crash family #7 runs on foot with
    // this write armed every 5 ticks), so a dead game can no longer route through it.
    // Disarming restores 1.0 exactly once so the game never keeps a stale 4x timer
    // outside a training session.
    if (typeof Memory !== "undefined" && typeof Memory.WriteFloat === "function") {
      if (cachedCar) {
        Memory.WriteFloat(0x00B7CB64, 1.5);
        timeScaleArmed = true;
      } else if (timeScaleArmed) {
        Memory.WriteFloat(0x00B7CB64, 1.0);
        timeScaleArmed = false;
      }
    }
  } catch (err) {
    // Fail silently so it never interrupts the control loop
  }
}

try {
  if (typeof Memory === "undefined" || typeof Memory.Allocate !== "function") {
    failOnce("Memory.Allocate", "Memory API not available on this host");
  } else {
    const allocated = Memory.Allocate(MEMORY);
    if (typeof allocated !== "number" || !isFinite(allocated) || allocated <= 0) {
      failOnce("Memory.Allocate", "allocation returned " + allocated);
    } else {
      address = allocated;
      // Explicit zeroing: C-level alike allocation is not guaranteed to be
      // clean, and control must never start from an unowned guess.
      for (const offset of [0, 1]) writeU8(offset, 0);
      for (const offset of [4, 8, 20]) writeU32(offset, 0);
      writeF32(12, 0.0);
      writeF32(16, 0.0);
      controlEvent({
        version: PROTOCOL_VERSION, event: "allocated", address: address >>> 0, size: MEMORY,
      });
    }
  }
} catch (error) {
  failOnce("Memory.Allocate", error);
}

resolveKeys();
setInterval(controlTick, CONTROL_TICK_MS);
