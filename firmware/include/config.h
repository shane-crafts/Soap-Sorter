// Pin map and default settings for the soap sorter controller (ESP32 DevKit V1).
// Avoid GPIO 0/2/12/15 for inputs (boot straps), 6-11 (flash), 34-39 (input-only, no pull-ups).
#pragma once

// ---- pins ------------------------------------------------------------------
#define PIN_SERVO        13   // servo signal (orange/yellow wire)
#define PIN_IR           27   // IR sensor OUT (sensor powered from 3V3!)
#define PIN_BUTTON       25   // tactile button to GND: press = E-STOP, press again = RESUME
#define PIN_BUZZER       19   // buzzer + (through an NPN transistor if it draws > 20 mA)
#define PIN_LED_BOARD     2   // blue on-board LED
#define PIN_LED_GREEN    -1   // optional external LEDs (via 220 ohm); -1 = not fitted
#define PIN_LED_RED      -1   //   suggested pins if you add them: green 16, red 17, yellow 4
#define PIN_LED_YELLOW   -1

// ---- hardware options -------------------------------------------------------
#ifndef BUZZER_PASSIVE
#define BUZZER_PASSIVE    0   // 0 = active buzzer (beeps on its own with DC). 1 = passive (needs a tone)
#endif
#define BUZZER_TONE_HZ 2700   // tone for a passive buzzer
#ifndef IR_ACTIVE_LOW
#define IR_ACTIVE_LOW     1   // 1 = OUT goes LOW when an object is detected (typical IR obstacle module)
#endif

// ---- servo ------------------------------------------------------------------
#define SERVO_MIN_US    500   // pulse for 0 deg   (MG996R / SG90: 500-2500 us)
#define SERVO_MAX_US   2500   // pulse for 180 deg
#define DEF_FLAT_DEG     90   // tray level under the camera
#define DEF_GOOD_DEG     50   // tray tilted to the GOOD bin
#define DEF_REJECT_DEG  130   // tray tilted to the REJECT bin
#define DEF_HOLD_MS     700   // how long the tray stays tilted
#define DEF_SPEED_DPS   180   // tilt speed, degrees per second (lower = gentler)

// ---- timing / safety ----------------------------------------------------------
#define SERIAL_BAUD          115200
#define LINK_TIMEOUT_MS        2000  // no message from the laptop for this long -> LINK LOST (tray flat)
#define DEF_DECISION_TIMEOUT   6000  // bar on tray, no SORT from laptop within this -> auto REJECT
#define IR_DEBOUNCE_MS           40
#define BUTTON_DEBOUNCE_MS       40
#define FW_VERSION            "1.0"
