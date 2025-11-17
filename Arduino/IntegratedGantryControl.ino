/*
  DEADSHOT H-Bot Gantry Control System
  
  SYSTEM DESCRIPTION:
  - H-bot belt configuration (both motors on single belt)
  - Motor kinematics: Right motor + Left motor = X motion
                      Right motor - Left motor = Y motion
  - GT2 belt, 60-tooth pulleys
  - 400 pulses/rev (likely 1/2 microstepping on 200-step motors)
  - Travel: ~600mm X, ~700mm Y
  - Limit switches: X-axis (right), Y-axis (bottom)
  - Home position: (30, 30) after backing off from limits
  
  COORDINATE SYSTEM:
  - Physical origin (0,0) is at BOTH limit switches (right, bottom)
  - After homing, gantry backs off to (~10, ~10) then moves to workspace center
  - Workspace center = (MAX_X/2, MAX_Y/2) in absolute coordinates
  - If USE_CENTER_COORDINATES = true:
    * User coordinates are centered at workspace center (0,0) = center
    * User coordinates range from (-MAX_X/2, -MAX_Y/2) to (+MAX_X/2, +MAX_Y/2)
    * Internally, all positions stored as ABSOLUTE (0 to MAX_X/Y)
    * Transforms applied at command input/output boundaries
  - If USE_CENTER_COORDINATES = false:
    * User coordinates = absolute coordinates (0 to MAX_X, 0 to MAX_Y)
  
  SETUP PROCEDURE:
  1. Power on, send 'H' to home
  2. Use 'G,x,y' commands to find maximum bounds
  3. Update MAX_X and MAX_Y in code
  4. Re-upload with correct bounds
*/

//650

#include <AccelStepper.h>

//////////////////// PIN MAPPING ////////////////////
constexpr uint8_t PIN_LIM_X   = 4;   // X-axis limit (right side, 0mm)
constexpr uint8_t PIN_LIM_Y   = 2;   // Y-axis limit (bottom, 0mm)

// Joystick
constexpr uint8_t PIN_JOY_X   = A0;
constexpr uint8_t PIN_JOY_Y   = A1;
constexpr uint8_t PIN_JOY_PUSH= 9;

// Button A
constexpr uint8_t PIN_BTN_A   = 8;

// RGB LED
constexpr uint8_t PIN_LED_R   = 3;
constexpr uint8_t PIN_LED_G   = 6;
constexpr uint8_t PIN_LED_B   = 5;

// Stepper Motors
constexpr uint8_t PIN_R_PUL   = 10;  // Right motor
constexpr uint8_t PIN_R_DIR   = 11;
constexpr uint8_t PIN_L_PUL   = 12;  // Left motor
constexpr uint8_t PIN_L_DIR   = 13;

//////////////////// MOTOR CONFIGURATION ////////////////////
const bool STEP_ACTIVE_LOW = true;
const bool R_DIR_INVERT    = false;  // Flip RIGHT motor direction
const bool L_DIR_INVERT    = false;  // Flip LEFT motor direction

// H-bot direction correction
// If your Y-axis moves opposite to expected, set this to true
const bool INVERT_Y_AXIS   = true;

//////////////////// H-BOT KINEMATICS ////////////////////
// GT2 belt: 2mm pitch
// 60-tooth pulley: 60 × 2mm = 120mm per revolution
// 400 pulses/rev (1/2 microstepping typical)
const float PULLEY_TEETH = 60.0f;
const float BELT_PITCH_MM = 2.0f;
const float MM_PER_REV = PULLEY_TEETH * BELT_PITCH_MM;  // 120mm
const float PULSES_PER_REV = 400.0f;
const float STEPS_PER_MM = PULSES_PER_REV / MM_PER_REV;  // 3.333 steps/mm

// H-bot kinematic equations:
// X motion: Both motors move same direction (R+, L+)
// Y motion: Motors move opposite directions (R+, L-)
// Therefore:
//   motorR_steps = (X + Y) × STEPS_PER_MM
//   motorL_steps = (X - Y) × STEPS_PER_MM
// Inverse:
//   X = (motorR + motorL) / 2 / STEPS_PER_MM
//   Y = (motorR - motorL) / 2 / STEPS_PER_MM

//////////////////// COORDINATE SYSTEM CONFIGURATION ////////////////////
const bool USE_CENTER_COORDINATES = true; 

//////////////////// HOMING CONFIGURATION ////////////////////
float HOMING_BACKOFF_MM = 20.0f;

float MAX_V_HOMING = 60.0f; 
float MAX_A_HOMING = 500.0f;

//////////////////// WORKSPACE BOUNDS ////////////////////

float MAX_X = 560.0f;   // physical travel (mm)
float MAX_Y = 640.0f;   // physical travel (mm)

// --- Software safety margin (mm) ---
// This margin keeps the gantry away from the physical limits
float SOFT_MARGIN = 20.0f;

//////////////////// SPEED LIMITS ////////////////////
float MAX_V_MANUAL = 800.0f;         // Joystick control
float MAX_A_MANUAL = 2000.0f;

float MAX_V_MOVE = 1200.0f;          // G-code moves
float MAX_A_MOVE = 2000.0f;

// About ~1.0 m/s max speed
// constexpr float MAX_SPEED_STEPS  = 3500.0;   // steps/s  (~1050 mm/s)
// constexpr float MAX_ACCEL_STEPS  = 3000.0;   // steps/s^2 (~900 mm/s^2)

// // If you want a "fast mode", you can later try:
// constexpr float FAST_SPEED_STEPS = 4500.0;   // steps/s  (~1350 mm/s)
// constexpr float FAST_ACCEL_STEPS = 4500.0;   // steps/s^2 (~1350 mm/s^2)

//////////////////// SYSTEM STATE ////////////////////
struct DebouncedInput {
  uint8_t pin;
  bool state;
  bool lastRead;
  unsigned long lastChangeMs;
};

DebouncedInput limX{PIN_LIM_X, true, true, 0};
DebouncedInput limY{PIN_LIM_Y, true, true, 0};
DebouncedInput btnJoy{PIN_JOY_PUSH, true, true, 0};
DebouncedInput btnA{PIN_BTN_A, true, true, 0};

enum OpMode {
  MODE_STARTUP,
  MODE_NOT_HOMED, 
  MODE_IDLE,  
  MODE_HOMING,
  MODE_MANUAL,
  MODE_MOVING,
  MODE_ESTOP
};

OpMode mode = MODE_STARTUP;
String modeNames[] = {"STARTUP", "NOT_HOMED", "IDLE", "HOMING", "MANUAL", "MOVING", "ESTOP"};

AccelStepper stepR(AccelStepper::DRIVER, PIN_R_PUL, PIN_R_DIR);
AccelStepper stepL(AccelStepper::DRIVER, PIN_L_PUL, PIN_L_DIR);

// Current position in XY coordinates
float currentX = 0.0f;
float currentY = 0.0f;
bool isHomed = false;
bool justHomed = false;  // Flag to skip limit check right after homing

// Workspace center (calculated after bounds known)
float centerX = 0.0f;
float centerY = 0.0f;

//////////////////// COORDINATE CONVERSIONS ////////////////////

// Convert user coordinates to absolute physical coordinates
void userToAbsolute(float userX, float userY, float &absX, float &absY) {
  absX = userX + centerX;
  absY = userY + centerY;
}

// Convert absolute physical coordinates to user coordinates
void absoluteToUser(float absX, float absY, float &userX, float &userY) {
  userX = absX - centerX;
  userY = absY - centerY;
}

// Get current position in user coordinates
void getCurrentUserPosition(float &userX, float &userY) {
  absoluteToUser(currentX, currentY, userX, userY);
}

// Target position
float targetX = 0.0f;
float targetY = 0.0f;

String rxBuffer;
unsigned long lastStatus = 0;
const unsigned long STATUS_PERIOD_MS = 1000;

//////////////////// UTILITY FUNCTIONS ////////////////////

// Derived “safe box”
inline float softMinX() { return SOFT_MARGIN; }
inline float softMinY() { return SOFT_MARGIN; }
inline float softMaxX() { return MAX_X - SOFT_MARGIN; }
inline float softMaxY() { return MAX_Y - SOFT_MARGIN; }

static inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline void clampToSoft(float &x, float &y) {
  const float minX = SOFT_MARGIN;
  const float minY = SOFT_MARGIN;
  const float maxX = MAX_X - SOFT_MARGIN;
  const float maxY = MAX_Y - SOFT_MARGIN;
  x = constrain(x, minX, maxX);
  y = constrain(y, minY, maxY);
}

bool debounceRead(DebouncedInput &d) {
  bool raw = digitalRead(d.pin);
  unsigned long now = millis();
  if (raw != d.lastRead) {
    d.lastRead = raw;
    d.lastChangeMs = now;
  }
  if ((now - d.lastChangeMs) >= 25) {
    if (d.state != d.lastRead) {
      d.state = d.lastRead;
      return true;
    }
  }
  return false;
}

//////////////////// H-BOT KINEMATICS ////////////////////

// Convert XY position to motor steps
void xyToMotorSteps(float x, float y, long &stepsR, long &stepsL) {
  // Apply Y inversion if needed
  if (INVERT_Y_AXIS) {
    y = -y;
  }
  
  // H-bot: R = X+Y, L = X-Y
  stepsR = lroundf((x + y) * STEPS_PER_MM);
  stepsL = lroundf((x - y) * STEPS_PER_MM);
}

// Convert motor steps to XY position
void motorStepsToXY(long stepsR, long stepsL, float &x, float &y) {
  // Inverse: X = (R+L)/2, Y = (R-L)/2
  x = (stepsR + stepsL) / 2.0f / STEPS_PER_MM;
  y = (stepsR - stepsL) / 2.0f / STEPS_PER_MM;
  
  // Apply Y inversion if needed
  if (INVERT_Y_AXIS) {
    y = -y;
  }
}

// Update current XY position from motor positions
void updateCurrentPosition() {
  motorStepsToXY(stepR.currentPosition(), stepL.currentPosition(), currentX, currentY);
}

// Set target position and move there
void moveToXY(float sx, float sy, bool clamp=true) {
  // Apply soft limits
  if (clamp) clampToSoft(sx, sy);
  
  long stepsR, stepsL;
  xyToMotorSteps(sx, sy, stepsR, stepsL);
  
  stepR.moveTo(stepsR);
  stepL.moveTo(stepsL);
  
  Serial.print(F("MOVE: X="));
  Serial.print(sx, 2);
  Serial.print(F(" Y="));
  Serial.print(sy, 2);
  Serial.print(F(" (R="));
  Serial.print(stepsR);
  Serial.print(F(" L="));
  Serial.print(stepsL);
  Serial.println(F(")"));
}

// Set current position (for homing)
void setCurrentXY(float x, float y) {
  currentX = x;
  currentY = y;
  
  long stepsR, stepsL;
  xyToMotorSteps(x, y, stepsR, stepsL);
  
  stepR.setCurrentPosition(stepsR);
  stepL.setCurrentPosition(stepsL);
}

//////////////////// LED CONTROL ////////////////////
inline void setLedPWM(uint8_t r, uint8_t g, uint8_t b) {
  analogWrite(PIN_LED_R, r);
  analogWrite(PIN_LED_G, g);
  analogWrite(PIN_LED_B, b);
}

void setLedByMode() {
  switch (mode) {
    case MODE_STARTUP:    setLedPWM(255, 255, 0);   break; // Yellow
    case MODE_NOT_HOMED:  setLedPWM(255, 128, 0);   break; // Orange
    case MODE_IDLE:       setLedPWM(0, 255, 0);     break; // Green
    case MODE_HOMING:     setLedPWM(0, 255, 255);   break; // Cyan
    case MODE_MANUAL:     setLedPWM(0, 0, 255);     break; // Blue
    case MODE_MOVING:     setLedPWM(255, 0, 255);   break; // Magenta
    case MODE_ESTOP:      setLedPWM(255, 0, 0);     break; // Red
  }
}

//////////////////// MOTOR CONTROL ////////////////////
void setMotorLimits(float maxV, float maxA) {
  stepR.setMaxSpeed(maxV * STEPS_PER_MM);
  stepL.setMaxSpeed(maxV * STEPS_PER_MM);
  stepR.setAcceleration(maxA * STEPS_PER_MM);
  stepL.setAcceleration(maxA * STEPS_PER_MM);
}

void stopMotors() {
  stepR.stop();
  stepL.stop();
  updateCurrentPosition();
}

//////////////////// LIMIT SWITCH HANDLING ////////////////////
bool checkLimits() {
  // Don't trigger ESTOP during homing
  if (mode == MODE_HOMING) {
    return false;  // Limits are expected during homing
  }
  
  // Skip check right after homing
  if (justHomed) {
    return false;
  }
  
  if (!limX.state || !limY.state) {
    if (mode != MODE_ESTOP) {
      mode = MODE_ESTOP;
      stopMotors();
      setLedByMode();
      Serial.println(F("!!! LIMIT TRIGGERED - ESTOP !!!"));
      Serial.println(F("Home the system with 'H' command"));
    }
    return true;
  }
  return false;
}

//////////////////// HOMING SEQUENCE ////////////////////

void performHoming() {
  Serial.println(F("\n========== HOMING SEQUENCE =========="));
  mode = MODE_HOMING;
  setLedByMode();
  setMotorLimits(MAX_V_HOMING, MAX_A_HOMING);

  // ===== PHASE 1: X FAST SEEK (toward negative X) =====
  Serial.println(F("[HOME] X FAST SEEK"));
  setLedPWM(255, 0, 0);
  stepR.setSpeed(-MAX_V_HOMING * STEPS_PER_MM);
  stepL.setSpeed(-MAX_V_HOMING * STEPS_PER_MM);
  while (limX.state) { debounceRead(limX); stepR.runSpeed(); stepL.runSpeed(); delay(1); }
  // We are ON the X switch now -> define X=0 here
  // IMPORTANT: Also set Y=0 since limit switches define the physical origin (0,0)
  updateCurrentPosition();
  setCurrentXY(0.0f, 0.0f);
  delay(100);

  // ===== X BACKOFF (AWAY from switch) =====
  setLedPWM(255, 128, 0);
  setMotorLimits(MAX_V_HOMING, MAX_A_HOMING);
  moveToXY(HOMING_BACKOFF_MM, currentY, false);
  while (stepR.distanceToGo() != 0 || stepL.distanceToGo() != 0) { stepR.run(); stepL.run(); }
  stepR.setSpeed(0); stepL.setSpeed(0);
  delay(100);
  // Refresh currentX so subsequent moves don't use stale 0
  updateCurrentPosition();

  // ===== PHASE 2: Y FAST SEEK =====
  Serial.println(F("[HOME] Y FAST SEEK"));
  setLedPWM(255, 0, 0);
  stepR.setSpeed(+MAX_V_HOMING * STEPS_PER_MM);
  stepL.setSpeed(-MAX_V_HOMING * STEPS_PER_MM);
  while (limY.state) { debounceRead(limY); stepR.runSpeed(); stepL.runSpeed(); delay(1); }
  // We are ON the Y switch now -> define Y=0 here
  updateCurrentPosition();
  setCurrentXY(currentX, 0.0f);
  delay(100);

  // ===== Y BACKOFF (AWAY from switch) =====
  Serial.println(F("[HOME] Y BACKOFF FIXED"));
  setLedPWM(255, 128, 0);
  setMotorLimits(MAX_V_HOMING, MAX_A_HOMING);
  // Use the refreshed currentX (HOMING_BACKOFF_MM) so we don't drag X back to 0
  updateCurrentPosition();
  moveToXY(currentX, HOMING_BACKOFF_MM, false);   // +Y away from switch (flip sign if needed)
  while (stepR.distanceToGo() != 0 || stepL.distanceToGo() != 0) { stepR.run(); stepL.run(); }
  stepR.setSpeed(0); stepL.setSpeed(0);
  delay(1000);
  debounceRead(limX);
  debounceRead(limY);
  updateCurrentPosition();
  
  // ===== VERIFY POSITION AFTER BACKOFF =====
  Serial.print(F("[VERIFY] Position after backoff: X="));
  Serial.print(currentX, 2);
  Serial.print(F(" Y="));
  Serial.print(currentY, 2);
  Serial.print(F(" (Expected: ~"));
  Serial.print(HOMING_BACKOFF_MM, 1);
  Serial.print(F(", ~"));
  Serial.print(HOMING_BACKOFF_MM, 1);
  Serial.println(F(")"));

  // ===== MOVE TO CENTER =====
  centerX = MAX_X * 0.5f;
  centerY = MAX_Y * 0.5f;
  setLedPWM(255, 0, 0);
  Serial.print(F("[HOME] MOVE TO CENTER (")); Serial.print(centerX); Serial.print(F(", ")); Serial.print(centerY); Serial.println(F(")"));
  setMotorLimits(MAX_V_MOVE, MAX_A_MOVE);
  moveToXY(centerX, centerY);
  while (stepR.distanceToGo() != 0 || stepL.distanceToGo() != 0) { stepR.run(); stepL.run(); }

  Serial.println(F("========== HOMING COMPLETE =========="));
  isHomed = true;
  justHomed = true;
  mode = MODE_IDLE;
  setLedByMode();
  
}
//////////////////// STATUS ////////////////////
void sendStatus() {
  updateCurrentPosition();
  
  float userX, userY;
  getCurrentUserPosition(userX, userY);
  
  Serial.print(F("STATUS: "));
  Serial.print(modeNames[mode]);
  Serial.print(F(" | Homed: "));
  Serial.print(isHomed ? "YES" : "NO");
  
  if (USE_CENTER_COORDINATES) {
    // When using centered coordinates, show both user (centered) and absolute
    Serial.print(F(" | Pos(user): X="));
    Serial.print(userX, 2);
    Serial.print(F(" Y="));
    Serial.print(userY, 2);
    Serial.print(F(" [Abs: "));
    Serial.print(currentX, 1);
    Serial.print(F(","));
    Serial.print(currentY, 1);
    Serial.print(F("]"));
  } else {
    // When not using centered coordinates, show absolute only
    Serial.print(F(" | Pos(abs): X="));
    Serial.print(currentX, 2);
    Serial.print(F(" Y="));
    Serial.print(currentY, 2);
  }
  
  Serial.print(F(" | Lim: X="));
  Serial.print(limX.state ? "OK" : "TRIG");
  Serial.print(F(" Y="));
  Serial.println(limY.state ? "OK" : "TRIG");
}

//////////////////// HELP ////////////////////
void printHelp() {
  Serial.println(F("\n========== DEADSHOT H-BOT CONTROL =========="));
  Serial.println(F("SYSTEM CONFIGURATION:"));
  Serial.print(F("  Pulley: "));
  Serial.print(PULLEY_TEETH);
  Serial.println(F(" teeth"));
  Serial.print(F("  Steps/mm: "));
  Serial.println(STEPS_PER_MM, 3);
  Serial.print(F("  Max travel: X="));
  Serial.print(MAX_X);
  Serial.print(F("mm Y="));
  Serial.print(MAX_Y);
  Serial.println(F("mm"));
  Serial.print(F("  Home offset: "));
  Serial.println(F("mm"));
  
  // Serial.println(F("\nCOMMANDS:"));
  // Serial.println(F("  H           - Home the system (finds physical limits)"));
  // Serial.println(F("  T,x,y       - Move to X,Y position (mm)"));
  // Serial.println(F("  S           - Status report"));
  // Serial.println(F("  V           - Verbose pin states"));
  // Serial.println(F("  X           - Emergency stop"));
  // Serial.println(F("  0           - Clear ESTOP / go IDLE"));
  // Serial.println(F("  M           - Enable manual joystick"));
  // Serial.println(F("  ?           - This help"));
  
  // Serial.println(F("\nPARAMETER COMMANDS (P,KEY,VALUE):"));
  // Serial.println(F("  P,MAX_X,val   - Set X workspace size"));
  // Serial.println(F("  P,MAX_Y,val   - Set Y workspace size"));
  // Serial.println(F("  P,SOFT_M,val  - Set soft limit margin"));
  // Serial.println(F("  P,ASSUME_C,1  - Assume already at center (skip homing)"));

  Serial.println(F("============================================\n"));
}

//////////////////// COMMAND HANDLING ////////////////////
void handleCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  
  if (cmd.length() == 0) { Serial.println(F("ERR,EMPTY")); return; }
  
  // Parse command
  int commaIdx = cmd.indexOf(',');
  String mainCmd = (commaIdx > 0) ? cmd.substring(0, commaIdx) : cmd;
  if (mode == MODE_HOMING) return;

  // Sim-compatible
  if (1) {
     if (mainCmd == "H") {
      performHoming();
      return;
    }
    
    // I      → Idle (stop + stay in IDLE)
    if (mainCmd == "I") {
   
      mode = MODE_MOVING;
      moveToXY(centerX, centerY);
      setLedByMode();
      // Serial.println(F("[MODE] IDLE"));
      return;
    }

    // T,x,y  → Move to user coords
    if (mainCmd == "T" && commaIdx > 0) {
      int comma2 = cmd.indexOf(',', commaIdx + 1);
      if (comma2 > 0) {
        float userX = cmd.substring(commaIdx + 1, comma2).toFloat();
        float userY = cmd.substring(comma2 + 1).toFloat();
        
        // Convert to absolute coordinates
        float absX, absY;
        userToAbsolute(userX, userY, absX, absY);
        
        // Check bounds
        float minX = SOFT_MARGIN;
        float maxX = MAX_X - SOFT_MARGIN;
        float minY = SOFT_MARGIN;
        float maxY = MAX_Y - SOFT_MARGIN;
        
        if (absX < minX || absX > maxX || absY < minY || absY > maxY) {
          Serial.print(F("WARNING: Position ("));
          Serial.print(userX);
          Serial.print(F(", "));
          Serial.print(userY);
          Serial.print(F(") outside bounds!"));
          
          // Constrain
          absX = constrain(absX, minX, maxX);
          absY = constrain(absY, minY, maxY);
          
          Serial.print(F(" Constrained to ("));
          float newUserX, newUserY;
          absoluteToUser(absX, absY, newUserX, newUserY);
          Serial.print(newUserX, 1);
          Serial.print(F(", "));
          Serial.print(newUserY, 1);
          Serial.println(F(")"));
        }
        
        mode = MODE_MOVING;
        setLedByMode();
        moveToXY(absX, absY);

        uint32_t t_ms = millis();
        Serial.print("ACK_T,");
        Serial.print(absX, 1);
        Serial.print(",");
        Serial.print(absY, 1);
        Serial.print(",");
        Serial.println(t_ms); 
      } else {
        Serial.println(F("ERROR: T command format: T,x,y"));
      }
      return;
    }
    
    // U,x,y,vx,vy → Follow smart/planned point (ignore vx,vy here)
    if (mainCmd == "U" && commaIdx > 0) {
      // Parse only x,y, ignore trailing fields
      int c2 = cmd.indexOf(',', commaIdx + 1);
      if (c2 > 0) {
        // Find third comma (start of vx) and truncate there
        int c3 = cmd.indexOf(',', c2 + 1);
        String t = (c3 > 0) ? ("T" + cmd.substring(1, c3)) : ("T" + cmd.substring(1));
        handleCommand(t);
        return;
      }
    }

    // P,KEY,VAL  → Set parameters
    if (mainCmd == "P") {
      int c2 = cmd.indexOf(',', commaIdx + 1);
      if (c2 > 0) {
        String key = cmd.substring(commaIdx + 1, c2);
        key.toUpperCase();
        float val = cmd.substring(c2 + 1).toFloat();

        if (key == "MAX_V") {
          MAX_V_MOVE = max(1.0f, val);
          setMotorLimits(MAX_V_MOVE, MAX_A_MOVE);
          Serial.print(F("ACK,P,MAX_V,")); Serial.println(MAX_V_MOVE, 1);
          return;
        } else if (key == "MAX_A") {
          MAX_A_MOVE = max(100.0f, val);
          setMotorLimits(MAX_V_MOVE, MAX_A_MOVE);
          Serial.print(F("ACK,P,MAX_A,")); Serial.println(MAX_A_MOVE, 1);
          return;
        } else if (key == "MAX_X") {
          MAX_X = val; 
          centerX = MAX_X * 0.5f;  // Update center when bounds change
          Serial.print(F("ACK,P,MAX_X,")); Serial.println(MAX_X, 1);
          return;
        } else if (key == "MAX_Y") {
          MAX_Y = val; 
          centerY = MAX_Y * 0.5f;  // Update center when bounds change
          Serial.print(F("ACK,P,MAX_Y,")); Serial.println(MAX_Y, 1);
          return;
        } else if (key == "SOFT_M") {
          SOFT_MARGIN = val;
          Serial.print(F("ACK,P,SOFT_M,")); Serial.println(SOFT_MARGIN, 1);
          return;
        } else if (key == "ASSUME_C") {
          if (val > 0.5f) {
            centerX = MAX_X * 0.5f;
            centerY = MAX_Y * 0.5f;
            setCurrentXY(centerX, centerY);
            isHomed = true;
            justHomed = true;  // Skip limit check initially
            Serial.print(F("ACK,P,ASSUME_C,1 | Assumed position: ("));
            Serial.print(centerX, 1);
            Serial.print(F(","));
            Serial.print(centerY, 1);
            Serial.println(F(")"));
            setLedByMode();
          }
          return;
        }

        // Unknown key
        Serial.println(F("ERR,P,unknown_key"));
        return;
      }

      // Bad syntax (no second comma)
      Serial.println(F("ERR,P,syntax"));
      return;
    }

    // J - Manual mode
    if (cmd.startsWith("J")) { 
      mode = MODE_MANUAL;
      setLedByMode();
      Serial.println(F("[MODE] Manual joystick control"));
      Serial.println(F("Press Button A to return to IDLE"));
      return;
    }

    if (mainCmd == "Q") {
      sendStatus();
      return;
    }

    if (mainCmd == "TS") {
      uint32_t t_ms = millis();
      Serial.print("ACK_TS,");
      Serial.println(t_ms); 
      return;
    }

  }
  // Commands that work without homing
  if (1) {
    if (mainCmd == "?" || mainCmd == "HELP") {
      printHelp();
      return;
    }
    
    if (mainCmd == "V") {
      Serial.println(F("\n=== RAW PIN STATES ==="));
      Serial.print(F("X Limit (D4): "));
      Serial.println(digitalRead(PIN_LIM_X));
      Serial.print(F("Y Limit (D2): "));
      Serial.println(digitalRead(PIN_LIM_Y));
      Serial.print(F("Button A (D8): "));
      Serial.println(digitalRead(PIN_BTN_A));
      Serial.print(F("Joy X (A0): "));
      Serial.println(analogRead(PIN_JOY_X));
      Serial.print(F("Joy Y (A1): "));
      Serial.println(analogRead(PIN_JOY_Y));
      Serial.println(F("======================\n"));
      return;
    }
    
    if (mainCmd == "X") {
      stopMotors();
      Serial.println(F("[STOP] Motors stopped"));
      return;
    }
    
    if (mainCmd == "0") {
      if (mode == MODE_ESTOP && limX.state && limY.state) {
        Serial.println(F("[CLEAR] ESTOP cleared, but system NOT HOMED"));
        mode = MODE_NOT_HOMED;
        isHomed = false;
      } else {
        mode = MODE_IDLE;
      }
      setLedByMode();
      return;
    }

    if (!isHomed && mainCmd != "0") {
      Serial.println(F("ERROR: System not homed! Send 'H' to home first."));
      return;
    }
    
    if (mode == MODE_ESTOP) {
      Serial.println(F("ERROR: ESTOP active. Clear limits and send '0'"));
      return;
    }
  }
  
  Serial.print(F("Unknown command: "));
  Serial.println(cmd);
}

//////////////////// JOYSTICK CONTROL ////////////////////
//////////////////// JOYSTICK CONTROL ////////////////////
void handleJoystick() {
  if (mode != MODE_MANUAL) return;
  if (!isHomed) return;

  // Read stick
  int joyX = analogRead(PIN_JOY_X);
  int joyY = analogRead(PIN_JOY_Y);
  int deltaX = joyX - 512;
  int deltaY = joyY - 512;

  // Deadband
  const int DEADBAND = 50;
  if (abs(deltaX) < DEADBAND) deltaX = 0;
  if (abs(deltaY) < DEADBAND) deltaY = 0;

  // No intent → stop
  if (deltaX == 0 && deltaY == 0) {
    stepR.setSpeed(0);
    stepL.setSpeed(0);
    return;
  }

  // Convert to XY manual velocities (mm/s)
  float velX = (float)deltaX / 512.0f * MAX_V_MANUAL;
  float velY = -(float)deltaY / 512.0f * MAX_V_MANUAL;

  // Update our current absolute pos estimate (mm)
  updateCurrentPosition();

  // Soft bounds (mm)
  const float minX = SOFT_MARGIN;
  const float maxX = MAX_X - SOFT_MARGIN;
  const float minY = SOFT_MARGIN;
  const float maxY = MAX_Y - SOFT_MARGIN;

  const float EPS = 0.01f;

  // Clamp X component
  if ((velX < 0 && currentX <= (minX + EPS)) ||
      (velX > 0 && currentX >= (maxX - EPS))) {
    velX = 0.0f;
  }
  // Clamp Y component
  if ((velY < 0 && currentY <= (minY + EPS)) ||
      (velY > 0 && currentY >= (maxY - EPS))) {
    velY = 0.0f;
  }

  if (velX == 0.0f && velY == 0.0f) {
    stepR.setSpeed(0);
    stepL.setSpeed(0);
    return;
  }

  float speedR = (velX + velY) * STEPS_PER_MM;
  float speedL = (velX - velY) * STEPS_PER_MM;

  stepR.setSpeed(speedR);
  stepL.setSpeed(speedL);
}

//////////////////// SETUP ////////////////////
void setup() {
  Serial.begin(115200);
  delay(100);
  
  Serial.println(F("\n\n============================================"));
  Serial.println(F("   DEADSHOT H-BOT GANTRY CONTROL v1.0"));
  Serial.println(F("============================================"));
  
  pinMode(PIN_LIM_X, INPUT_PULLUP);
  pinMode(PIN_LIM_Y, INPUT_PULLUP);
  pinMode(PIN_JOY_PUSH, INPUT_PULLUP);
  pinMode(PIN_BTN_A, INPUT_PULLUP);
  
  pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_LED_G, OUTPUT);
  pinMode(PIN_LED_B, OUTPUT);
  
  pinMode(PIN_R_PUL, OUTPUT);
  pinMode(PIN_R_DIR, OUTPUT);
  pinMode(PIN_L_PUL, OUTPUT);
  pinMode(PIN_L_DIR, OUTPUT);
  
  digitalWrite(PIN_R_PUL, LOW);
  digitalWrite(PIN_R_DIR, LOW);
  digitalWrite(PIN_L_PUL, LOW);
  digitalWrite(PIN_L_DIR, LOW);
  
  stepR.setPinsInverted(R_DIR_INVERT, STEP_ACTIVE_LOW, false);
  stepL.setPinsInverted(L_DIR_INVERT, STEP_ACTIVE_LOW, false);
  
  stepR.setEnablePin(-1);
  stepL.setEnablePin(-1);
  
  setMotorLimits(MAX_V_HOMING, MAX_A_HOMING);
  
  // LED startup
  setLedPWM(255, 0, 0); delay(200);
  setLedPWM(0, 255, 0); delay(200);
  setLedPWM(0, 0, 255); delay(200);
  
  printHelp();
  
  // Serial.println(F("Initial limit states:"));
  // Serial.print(F("  X limit: "));
  // Serial.println(digitalRead(PIN_LIM_X) ? "NOT triggered" : "TRIGGERED");
  // Serial.print(F("  Y limit: "));
  // Serial.println(digitalRead(PIN_LIM_Y) ? "NOT triggered" : "TRIGGERED");
  
  mode = MODE_NOT_HOMED;
  setLedByMode();

  Serial.setTimeout(5);
}

//////////////////// MAIN LOOP ////////////////////
void loop() {
  // Check limits
  debounceRead(limX);
  debounceRead(limY);
  checkLimits();
  
  // Handle button A
  if (debounceRead(btnA)) {
    if (!btnA.state && mode == MODE_MANUAL) {

      setLedPWM(0, 255, 0);
      Serial.print(F("[JOY] MOVE TO CENTER (")); Serial.print(centerX); Serial.print(F(", ")); Serial.print(centerY); Serial.println(F(")"));
      setMotorLimits(MAX_V_MOVE, MAX_A_MOVE);
      moveToXY(centerX, centerY);
      while (stepR.distanceToGo() != 0 || stepL.distanceToGo() != 0) { stepR.run(); stepL.run(); }

      mode = MODE_IDLE;
      setLedByMode();
      Serial.println(F("[MODE] IDLE"));
    }
  }
  
  // Serial commands
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      if (rxBuffer.length() > 0) {   // only act on non-empty lines
        handleCommand(rxBuffer);
        rxBuffer = "";
      } else {
        // empty line -> ignore
      }
    } else if (c == '\r') {
      // ignore CR (Windows line endings send \r\n)
    } else {
      rxBuffer += c;
      if (rxBuffer.length() > 100) {
        // overlong/garbage line -> drop it to avoid parser confusion
        rxBuffer = "";
      }
    }
  }
  
  // Joystick control
  handleJoystick();
  
  // Run motors
  if (mode == MODE_MOVING) {
    // Clear justHomed flag once we start moving
    if (justHomed) {
      justHomed = false;
      Serial.println(F("[System ready - limit checking enabled]"));
    }
    
    stepR.run();
    stepL.run();
    
    // Check if move complete
    if (stepR.distanceToGo() == 0 && stepL.distanceToGo() == 0) {
      updateCurrentPosition();
      
      float userX, userY;
      getCurrentUserPosition(userX, userY);
      
      Serial.print(F("ARRIVED: "));
      Serial.print(F("X="));
      Serial.print(userX, 2);
      Serial.print(F(" Y="));
      Serial.println(userY, 2);

      mode = MODE_IDLE;
      setLedByMode();
    }
  } else if (mode == MODE_MANUAL) {
    // Clear justHomed flag when entering manual mode
    if (justHomed) {
      justHomed = false;
      Serial.println(F("[System ready - limit checking enabled]"));
    }
    
    stepR.runSpeed();
    stepL.runSpeed();
  }
  
  // Periodic status
  unsigned long now = millis();
  if (now - lastStatus >= STATUS_PERIOD_MS) {
    lastStatus = now;
    sendStatus();
  }
  
  delayMicroseconds(100);
}
