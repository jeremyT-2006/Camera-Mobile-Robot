#include <Arduino.h>

// Chan dieu khien mach cau H (L298N / TB6612FNG)
const int ENA_L = 5;   // PWM Banh Trai
const int IN1_L = 6;
const int IN2_L = 7;

const int ENB_R = 9;   // PWM Banh Phai
const int IN3_R = 10;
const int IN4_R = 11;

const float WHEEL_BASE = 0.22;  // Khoang cach giua 2 banh (met)
const float MAX_SPEED  = 0.45;  // Van toc toi da (m/s)
const unsigned long WATCHDOG_MS = 500;

uint8_t rx_buf[10];
uint8_t rx_idx = 0;
unsigned long last_pkt_time = 0;

void setMotor(int pwmPin, int inA, int inB, int pwmVal) {
  pwmVal = constrain(pwmVal, -255, 255);
  if (pwmVal > 0) {
    digitalWrite(inA, HIGH);
    digitalWrite(inB, LOW);
    analogWrite(pwmPin, pwmVal);
  } else if (pwmVal < 0) {
    digitalWrite(inA, LOW);
    digitalWrite(inB, HIGH);
    analogWrite(pwmPin, -pwmVal);
  } else {
    digitalWrite(inA, LOW);
    digitalWrite(inB, LOW);
    analogWrite(pwmPin, 0);
  }
}

void driveDifferential(float v_lin, float w_ang) {
  float v_r = v_lin + (w_ang * WHEEL_BASE) / 2.0;
  float v_l = v_lin - (w_ang * WHEEL_BASE) / 2.0;

  int pwm_l = (int)((v_l / MAX_SPEED) * 255.0);
  int pwm_r = (int)((v_r / MAX_SPEED) * 255.0);

  setMotor(ENA_L, IN1_L, IN2_L, pwm_l);
  setMotor(ENB_R, IN3_R, IN4_R, pwm_r);
}

void stopMotors() {
  setMotor(ENA_L, IN1_L, IN2_L, 0);
  setMotor(ENB_R, IN3_R, IN4_R, 0);
}

void setup() {
  Serial.begin(115200);
  pinMode(ENA_L, OUTPUT); pinMode(IN1_L, OUTPUT); pinMode(IN2_L, OUTPUT);
  pinMode(ENB_R, OUTPUT); pinMode(IN3_R, OUTPUT); pinMode(IN4_R, OUTPUT);
  stopMotors();
  last_pkt_time = millis();
}

void loop() {
  while (Serial.available() > 0) {
    uint8_t b = Serial.read();

    if (rx_idx == 0 && b != 0xAA) continue;
    if (rx_idx == 1 && b != 0x55) {
      rx_idx = (b == 0xAA) ? 1 : 0;
      continue;
    }

    rx_buf[rx_idx++] = b;

    if (rx_idx == 10) {
      uint8_t chk = 0;
      for (int i = 2; i < 9; i++) chk ^= rx_buf[i];

      if (chk == rx_buf[9]) {
        uint8_t cmd = rx_buf[2];
        int16_t v_mms   = (int16_t)(rx_buf[3] | (rx_buf[4] << 8));
        int16_t w_mrads = (int16_t)(rx_buf[5] | (rx_buf[6] << 8));

        if (cmd == 0x00) {
          stopMotors();
        } else {
          driveDifferential(v_mms / 1000.0, w_mrads / 1000.0);
        }
        last_pkt_time = millis();
      }
      rx_idx = 0;
    }
  }

  // Tu dong dung xe neu mat tin hieu tu Jetson qua 0.5 giay
  if (millis() - last_pkt_time > WATCHDOG_MS) {
    stopMotors();
  }
}
