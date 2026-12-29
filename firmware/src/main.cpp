// Soap sorter controller - ESP32 DevKit V1
//
// The laptop does the vision and decides GOOD / REJECT; this board moves the tray and watches the
// sensor and the button. It talks to the laptop over USB serial (115200 baud), one text line per message.
//
// Laptop -> ESP32                       ESP32 -> laptop
//   PING                 -> PONG           READY <version>         after boot
//   HB                   (heartbeat)       BAR 1 / BAR 0           IR sensor: bar arrived / left
//   SORT GOOD|REJECT     -> ACK, DONE      ESTOP / RESUME          button pressed
//   ANGLE <deg>          -> OK             AUTO REJECT             no decision arrived in time
//   SET <key> <value>    -> OK             LINK LOST / LINK OK     laptop stopped / started talking
//   SERVO OFF            -> OK             ERR <reason>
//   SWEEP <s>            -> OK             (diagnostic: move 30<->150 deg for s seconds)
//   SERVOPIN <n>         -> OK             (diagnostic: output the servo signal on GPIO n)
//   LED OFF|G|R|Y        -> OK
//   BEEP <n> [ms]        -> OK
//   STATUS               -> STATUS ...
//   SET keys: FLAT GOOD REJECT HOLD SPEED TIMEOUT IRLOW
//
// Safety, handled here so it works even if the laptop freezes:
//   * Button = E-STOP: servo released at once, all commands refused until the button is pressed again.
//   * Laptop silent for 2 s: tray returns flat, bars are ignored, LED blinks.
//   * Bar on the tray but no decision within the timeout: it is sent to REJECT.

#include <Arduino.h>
#include <ESP32Servo.h>
#include "config.h"

// ------------------------------------------------------------------ state
enum class Mode { IDLE, SORTING, ESTOP };
enum class Phase { TILT, HOLD, RETURN };

struct Settings {
  float flat = DEF_FLAT_DEG, good = DEF_GOOD_DEG, reject = DEF_REJECT_DEG;
  uint32_t holdMs = DEF_HOLD_MS;
  float speedDps = DEF_SPEED_DPS;
  uint32_t decisionTimeoutMs = DEF_DECISION_TIMEOUT;
  bool irActiveLow = IR_ACTIVE_LOW;
} cfg;

Servo servo;
Mode mode = Mode::IDLE;
Phase phase = Phase::TILT;
bool sortIsGood = false;
uint32_t phaseStart = 0;

float angleNow = DEF_FLAT_DEG, angleTarget = DEF_FLAT_DEG;
bool servoAttached = false;
uint32_t lastStep = 0;
int servoPin = PIN_SERVO;      // changeable with SERVOPIN for wiring checks
uint32_t sweepUntil = 0;        // SWEEP diagnostic: keep moving until this time

uint32_t lastHeard = 0;
bool linkEverSeen = false, linkUp = false;

bool barPresent = false, irRawLast = false;
uint32_t irChangedAt = 0, barSince = 0;
bool decisionPending = false;

bool btnRawLast = false, btnStable = false;
uint32_t btnChangedAt = 0;

char ledState = 'O';  // O(ff) G R Y
int beepsLeft = 0;
uint32_t beepOnMs = 120, beepNextAt = 0;
bool beepOn = false;

String rx;

// ------------------------------------------------------------------ outputs
void ledPin(int pin, bool on) {
  if (pin >= 0) digitalWrite(pin, on ? HIGH : LOW);
}

void showLeds(uint32_t now) {
  bool blinkSlow = (now / 400) % 2, blinkFast = (now / 120) % 2;
  bool g = false, r = false, y = false, board = false;
  if (mode == Mode::ESTOP) {
    r = blinkFast; board = blinkFast;
  } else if (linkEverSeen && !linkUp) {
    y = blinkSlow; board = blinkSlow;
  } else {
    g = ledState == 'G'; r = ledState == 'R'; y = ledState == 'Y';
    board = (ledState == 'R' || ledState == 'Y');
  }
  ledPin(PIN_LED_GREEN, g); ledPin(PIN_LED_RED, r); ledPin(PIN_LED_YELLOW, y);
  ledPin(PIN_LED_BOARD, board);
}

void buzzer(bool on) {
#if BUZZER_PASSIVE
  if (on) tone(PIN_BUZZER, BUZZER_TONE_HZ); else noTone(PIN_BUZZER);
#else
  digitalWrite(PIN_BUZZER, on ? HIGH : LOW);
#endif
}

void beep(int n, uint32_t ms) {
  beepsLeft = n; beepOnMs = ms; beepOn = false; beepNextAt = millis();
}

void updateBuzzer(uint32_t now) {
  if (beepsLeft <= 0 && !beepOn) return;
  if ((int32_t)(now - beepNextAt) < 0) return;
  if (!beepOn) {
    buzzer(true); beepOn = true; beepNextAt = now + beepOnMs;
  } else {
    buzzer(false); beepOn = false; beepsLeft--; beepNextAt = now + beepOnMs;
  }
}

// ------------------------------------------------------------------ servo
void servoAttach() {
  if (!servoAttached) {
    servo.setPeriodHertz(50);
    servo.attach(servoPin, SERVO_MIN_US, SERVO_MAX_US);
    servoAttached = true;
  }
}

void servoWrite(float deg) {
  deg = constrain(deg, 0.0f, 180.0f);
  servo.writeMicroseconds(SERVO_MIN_US + (int)((SERVO_MAX_US - SERVO_MIN_US) * deg / 180.0f));
}

void servoRelease() {
  if (servoAttached) { servo.detach(); servoAttached = false; }
}

void jumpTo(float deg) {  // immediate (used when the true position is unknown)
  servoAttach(); angleNow = angleTarget = deg; servoWrite(deg);
}

void moveTo(float deg) {  // smooth, via updateServo()
  servoAttach(); angleTarget = constrain(deg, 0.0f, 180.0f);
}

bool atTarget() { return fabsf(angleNow - angleTarget) < 0.01f; }

void updateServo(uint32_t now) {
  if (!servoAttached) { lastStep = now; return; }
  uint32_t dt = now - lastStep;
  if (dt < 10) return;
  lastStep = now;
  if (atTarget()) return;
  float step = cfg.speedDps * dt / 1000.0f;
  float diff = angleTarget - angleNow;
  angleNow = fabsf(diff) <= step ? angleTarget : angleNow + (diff > 0 ? step : -step);
  servoWrite(angleNow);
}

// ------------------------------------------------------------------ sorting sequence
void startSort(bool good) {
  sortIsGood = good;
  decisionPending = false;
  mode = Mode::SORTING;
  phase = Phase::TILT;
  moveTo(good ? cfg.good : cfg.reject);
}

void updateSweep(uint32_t now) {
  if (!sweepUntil) return;
  if (mode != Mode::IDLE || (int32_t)(now - sweepUntil) >= 0) {
    sweepUntil = 0;
    if (mode == Mode::IDLE) moveTo(cfg.flat);
    Serial.println("SWEEP DONE");
    return;
  }
  if (atTarget()) moveTo(angleTarget < 90 ? 150 : 30);
}

void updateSort(uint32_t now) {
  if (mode != Mode::SORTING) return;
  switch (phase) {
    case Phase::TILT:
      if (atTarget()) { phase = Phase::HOLD; phaseStart = now; }
      break;
    case Phase::HOLD:
      if (now - phaseStart >= cfg.holdMs) { phase = Phase::RETURN; moveTo(cfg.flat); }
      break;
    case Phase::RETURN:
      if (atTarget()) {
        mode = Mode::IDLE;
        Serial.println(sortIsGood ? "DONE GOOD" : "DONE REJECT");
      }
      break;
  }
}

void enterEstop() {
  servoRelease();
  mode = Mode::ESTOP;
  decisionPending = false;
  beep(1, 600);
  Serial.println("ESTOP");
}

void leaveEstop() {
  mode = Mode::IDLE;
  jumpTo(cfg.flat);
  beep(2, 80);
  Serial.println("RESUME");
}

// ------------------------------------------------------------------ inputs
void updateIr(uint32_t now) {
  bool raw = digitalRead(PIN_IR) == (cfg.irActiveLow ? LOW : HIGH);
  if (raw != irRawLast) { irRawLast = raw; irChangedAt = now; }
  if (raw != barPresent && now - irChangedAt >= IR_DEBOUNCE_MS) {
    barPresent = raw;
    Serial.println(barPresent ? "BAR 1" : "BAR 0");
    if (barPresent && mode == Mode::IDLE && linkUp) { decisionPending = true; barSince = now; }
    if (!barPresent) decisionPending = false;
  }
  // laptop alive but silent about this bar for too long -> fail safe to REJECT
  if (decisionPending && mode == Mode::IDLE && linkUp && now - barSince >= cfg.decisionTimeoutMs) {
    Serial.println("AUTO REJECT");
    beep(3, 80);
    ledState = 'R';
    startSort(false);
  }
}

void updateButton(uint32_t now) {
  bool raw = digitalRead(PIN_BUTTON) == LOW;  // pull-up, pressed = LOW
  if (raw != btnRawLast) { btnRawLast = raw; btnChangedAt = now; }
  if (raw != btnStable && now - btnChangedAt >= BUTTON_DEBOUNCE_MS) {
    btnStable = raw;
    if (btnStable) {  // on press
      if (mode == Mode::ESTOP) leaveEstop(); else enterEstop();
    }
  }
}

void updateLink(uint32_t now) {
  // signed difference: a message handled after `now` was sampled makes lastHeard > now
  bool up = linkEverSeen && (int32_t)(now - lastHeard) < (int32_t)LINK_TIMEOUT_MS;
  if (up == linkUp) return;
  linkUp = up;
  if (!up) {
    Serial.println("LINK LOST");
    decisionPending = false;
    if (mode == Mode::IDLE) moveTo(cfg.flat);  // a sort already under way is allowed to finish
  } else {
    Serial.println("LINK OK");
  }
}

// ------------------------------------------------------------------ commands
void printStatus() {
  const char *m = mode == Mode::IDLE ? "IDLE" : mode == Mode::SORTING ? "SORTING" : "ESTOP";
  Serial.printf("STATUS mode=%s bar=%d ir_raw=%d button=%d angle=%.0f servo=%s flat=%.0f good=%.0f reject=%.0f "
                "hold=%u speed=%.0f timeout=%u irlow=%d link=%d\n",
                m, barPresent, digitalRead(PIN_IR), digitalRead(PIN_BUTTON) == LOW, angleNow,
                servoAttached ? "on" : "off", cfg.flat, cfg.good, cfg.reject, cfg.holdMs, cfg.speedDps,
                cfg.decisionTimeoutMs, cfg.irActiveLow, linkUp);
}

void handleSet(const String &key, float v) {
  if (key == "FLAT") cfg.flat = v;
  else if (key == "GOOD") cfg.good = v;
  else if (key == "REJECT") cfg.reject = v;
  else if (key == "HOLD") cfg.holdMs = (uint32_t)v;
  else if (key == "SPEED") cfg.speedDps = max(10.0f, v);
  else if (key == "TIMEOUT") cfg.decisionTimeoutMs = (uint32_t)v;
  else if (key == "IRLOW") { cfg.irActiveLow = v != 0; irRawLast = !irRawLast; }
  else { Serial.println("ERR unknown key"); return; }
  Serial.printf("OK SET %s %g\n", key.c_str(), v);
}

void handleLine(String line) {
  line.trim();
  if (line.isEmpty()) return;
  lastHeard = millis();
  linkEverSeen = true;
  line.toUpperCase();
  int sp = line.indexOf(' ');
  String cmd = sp < 0 ? line : line.substring(0, sp);
  String arg = sp < 0 ? "" : line.substring(sp + 1);
  arg.trim();

  if (cmd == "HB") return;
  if (cmd == "PING") { Serial.println("PONG"); return; }
  if (cmd == "STATUS") { printStatus(); return; }
  if (cmd == "BEEP") {
    int n = arg.toInt(); int s2 = arg.indexOf(' ');
    beep(max(1, n), s2 < 0 ? 120 : arg.substring(s2 + 1).toInt());
    Serial.println("OK BEEP"); return;
  }
  if (cmd == "LED") {
    ledState = arg.length() ? arg[0] : 'O';
    if (ledState != 'G' && ledState != 'R' && ledState != 'Y') ledState = 'O';
    Serial.println("OK LED"); return;
  }
  if (cmd == "SET") {
    int s2 = arg.indexOf(' ');
    if (s2 < 0) { Serial.println("ERR usage: SET <key> <value>"); return; }
    handleSet(arg.substring(0, s2), arg.substring(s2 + 1).toFloat()); return;
  }
  // commands below move the servo
  if (mode == Mode::ESTOP) { Serial.println("ERR ESTOP"); return; }
  if (mode == Mode::SORTING) { Serial.println("ERR BUSY"); return; }
  if (cmd == "SORT") {
    if (arg == "GOOD" || arg == "REJECT") {
      Serial.printf("ACK SORT %s\n", arg.c_str());
      startSort(arg == "GOOD");
    } else {
      Serial.println("ERR usage: SORT GOOD|REJECT");
    }
  } else if (cmd == "ANGLE") {
    moveTo(arg.toFloat());
    Serial.printf("OK ANGLE %.0f\n", angleTarget);
  } else if (cmd == "SWEEP") {
    sweepUntil = millis() + (uint32_t)(max(1L, arg.toInt()) * 1000);
    moveTo(30);
    Serial.printf("OK SWEEP %lds on pin %d\n", max(1L, arg.toInt()), servoPin);
  } else if (cmd == "SERVOPIN") {
    int pin = arg.toInt();
    if (pin < 0 || pin > 33 || (pin >= 6 && pin <= 11)) { Serial.println("ERR bad pin"); return; }
    servoRelease(); servoPin = pin; jumpTo(angleNow);
    Serial.printf("OK SERVOPIN %d\n", servoPin);
  } else if (cmd == "SERVO") {
    if (arg == "OFF") { servoRelease(); Serial.println("OK SERVO OFF"); }
    else { jumpTo(angleNow); Serial.println("OK SERVO ON"); }
  } else {
    Serial.println("ERR unknown command");
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') { if (rx.length()) handleLine(rx); rx = ""; }
    else if (rx.length() < 96) rx += c;
  }
}

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(PIN_IR, INPUT_PULLUP);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_BUZZER, OUTPUT);
  buzzer(false);
  for (int p : {PIN_LED_BOARD, PIN_LED_GREEN, PIN_LED_RED, PIN_LED_YELLOW})
    if (p >= 0) { pinMode(p, OUTPUT); digitalWrite(p, LOW); }

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  jumpTo(cfg.flat);

  irRawLast = barPresent = digitalRead(PIN_IR) == (cfg.irActiveLow ? LOW : HIGH);
  btnRawLast = btnStable = digitalRead(PIN_BUTTON) == LOW;
  beep(1, 60);
  Serial.printf("READY soap-sorter-fw %s\n", FW_VERSION);
}

void loop() {
  uint32_t now = millis();
  readSerial();
  updateButton(now);
  updateLink(now);
  updateIr(now);
  updateSort(now);
  updateSweep(now);
  updateServo(now);
  updateBuzzer(now);
  showLeds(now);
}
