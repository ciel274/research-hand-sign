*= = == == == == == == == == == == == == == == == == == == == == == == == == ==
     == == == == == == == == == == == ==
     *uHand × MediaPipe 手話認識システム 連携用プログラム(.ino) * == == == == ==
     == == == == == == == == == == == == == == == == == == == == == == == == ==
     == == == == == == ==
     ==
         * ・SSID / パスワードの定義不要（Wi -
             Fi *モジュールや本体の自動接続設定をそのまま使用） ・Arduino IDE
                     *でそのままエラーなくコンパイル・書き込み可能 * /

#include <Arduino.h>

#if defined(ESP32)
#include <ESP32Servo.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#define HAS_UDP_WIFI 1
#elif defined(ARDUINO_UNOR4_WIFI)
#include <Servo.h>
#include <WiFiS3.h>
#include <WiFiUdp.h>
#define HAS_UDP_WIFI 1
#else
#include <Servo.h>
#define HAS_UDP_WIFI 0
#endif

#if HAS_UDP_WIFI
                 const unsigned int UDP_PORT = 8888;
WiFiUDP udp;
char udpBuffer[256];
#endif

Servo servos[6];

// Hiwonder uHand UNO 公式ピン配置
// Pin 7:親指, Pin 6:人差し指, Pin 5:中指, Pin 4:薬指, Pin 3:小指, Pin 2:手首
const uint8_t SERVO_PINS[6] = {7, 6, 5, 4, 3, 2};

// 各指を「開いたとき(0%)」と「握ったとき(100%)」のサーボ角度 (0〜180度)
int OPEN_ANGLE[5] = {15, 165, 165, 165, 165};
int CLOSE_ANGLE[5] = {165, 15, 15, 15, 15};

struct SignPose {
  const char *label;
  uint8_t bend[5]; // {親指, 人差し指, 中指, 薬指, 小指} 0%(伸ばす)〜100%(握る)
};

// MediaPipe 録画データから抽出した全46文字の指の曲げ率 (%)
const int NUM_SIGNS = 46;
const SignPose SIGN_TABLE[] = {
    {"a", {10, 100, 100, 100, 100}},  {"e", {65, 98, 100, 100, 100}},
    {"ha", {48, 6, 9, 100, 93}},      {"he", {22, 100, 100, 100, 7}},
    {"hi", {29, 4, 100, 100, 100}},   {"ho", {27, 12, 11, 10, 7}},
    {"hu", {20, 2, 100, 100, 100}},   {"i", {22, 100, 100, 100, 8}},
    {"ka", {8, 3, 32, 75, 80}},       {"ke", {58, 7, 5, 4, 1}},
    {"ki", {31, 1, 100, 100, 11}},    {"ko", {6, 31, 26, 24, 18}},
    {"ku", {4, 10, 8, 6, 6}},         {"ma", {13, 5, 6, 5, 81}},
    {"me", {9, 73, 4, 7, 8}},         {"mi", {42, 7, 7, 6, 71}},
    {"mo", {8, 5, 100, 100, 100}},    {"mu", {14, 6, 100, 100, 100}},
    {"na", {14, 5, 7, 100, 100}},     {"ne", {11, 4, 3, 2, 4}},
    {"ni", {48, 4, 9, 100, 87}},      {"nn", {35, 7, 41, 72, 60}},
    {"no", {30, 10, 90, 95, 83}},     {"nu", {12, 62, 96, 100, 97}},
    {"o", {19, 91, 100, 100, 90}},    {"ra", {25, 5, 11, 100, 100}},
    {"re", {15, 2, 100, 100, 100}},   {"ri", {29, 3, 5, 100, 89}},
    {"ro", {27, 23, 75, 100, 100}},   {"ru", {17, 4, 6, 100, 100}},
    {"sa", {32, 100, 100, 100, 100}}, {"se", {34, 100, 3, 100, 100}},
    {"si", {10, 4, 13, 100, 100}},    {"so", {38, 4, 93, 100, 100}},
    {"su", {18, 3, 4, 100, 100}},     {"ta", {9, 100, 100, 100, 100}},
    {"te", {14, 6, 5, 2, 2}},         {"ti", {43, 100, 100, 100, 9}},
    {"to", {33, 3, 2, 100, 100}},     {"tu", {14, 99, 100, 13, 2}},
    {"u", {27, 5, 6, 100, 100}},      {"wa", {37, 5, 4, 7, 100}},
    {"wo", {12, 78, 91, 93, 80}},     {"ya", {11, 100, 100, 100, 9}},
    {"yo", {40, 7, 9, 6, 10}},        {"yu", {27, 4, 5, 5, 95}},
};

int bendToAngle(int fingerIdx, int bendPercent) {
  bendPercent = constrain(bendPercent, 0, 100);
  return map(bendPercent, 0, 100, OPEN_ANGLE[fingerIdx],
             CLOSE_ANGLE[fingerIdx]);
}

void setFingerBends(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4,
                    int wristAngle = 90) {
  uint8_t bends[5] = {b0, b1, b2, b3, b4};
  for (int i = 0; i < 5; i++) {
    servos[i].write(constrain(bendToAngle(i, bends[i]), 0, 180));
  }
  servos[5].write(constrain(wristAngle, 0, 180));
}

bool isDynamicSign(const String &cmd) {
  return cmd.equalsIgnoreCase("no") || cmd.equalsIgnoreCase("ri") ||
         cmd.equalsIgnoreCase("nn") || cmd.equalsIgnoreCase("mo") ||
         cmd.equalsIgnoreCase("wo");
}

bool playSignByLabel(const String &cmd) {
  for (int i = 0; i < NUM_SIGNS; i++) {
    if (cmd.equalsIgnoreCase(SIGN_TABLE[i].label)) {
      Serial.print("Sign: ");
      Serial.println(SIGN_TABLE[i].label);
      setFingerBends(SIGN_TABLE[i].bend[0], SIGN_TABLE[i].bend[1],
                     SIGN_TABLE[i].bend[2], SIGN_TABLE[i].bend[3],
                     SIGN_TABLE[i].bend[4], 90);
      if (isDynamicSign(cmd)) {
        delay(220);
        servos[5].write(60);
        delay(280);
        servos[5].write(120);
        delay(280);
        servos[5].write(90);
      }
      return true;
    }
  }
  return false;
}

// "#001P1500#002P1800..." 形式の解析
void parseHashCommand(const String &line) {
  int pos = 0;
  while (pos < (int)line.length()) {
    int hashIdx = line.indexOf('#', pos);
    if (hashIdx == -1)
      break;
    int pIdx = line.indexOf('P', hashIdx);
    if (pIdx == -1)
      break;
    int id = line.substring(hashIdx + 1, pIdx).toInt();
    int endIdx = pIdx + 1;
    while (endIdx < (int)line.length() && isDigit(line.charAt(endIdx)))
      endIdx++;
    int pwm = line.substring(pIdx + 1, endIdx).toInt();
    if (id >= 1 && id <= 5) {
      int bend = map(constrain(pwm, 1500, 2500), 1500, 2500, 0, 100);
      servos[id - 1].write(bendToAngle(id - 1, bend));
    } else if (id == 6) {
      servos[5].writeMicroseconds(constrain(pwm, 500, 2500));
    }
    pos = endIdx;
  }
}

// "10,100,100,100,100,90" (各指の曲げ率0〜100% + 手首角度) の解析
void parseCsvCommand(const String &line) {
  int idx = 0, start = 0;
  for (int i = 0; i <= (int)line.length() && idx < 6; i++) {
    if (i == (int)line.length() || line.charAt(i) == ',') {
      String token = line.substring(start, i);
      token.trim();
      if (token.length() > 0) {
        int val = token.toInt();
        if (idx < 5) {
          servos[idx].write(bendToAngle(idx, constrain(val, 0, 100)));
        } else {
          servos[5].write(constrain(val, 0, 180));
        }
      }
      idx++;
      start = i + 1;
    }
  }
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0)
    return;

  if (line.equalsIgnoreCase("open")) {
    setFingerBends(0, 0, 0, 0, 0, 90);
  } else if (line.equalsIgnoreCase("fist")) {
    setFingerBends(100, 100, 100, 100, 100, 90);
  } else if (line.equalsIgnoreCase("demo")) {
    const char *demoSeq[] = {"a", "i", "u", "e", "o"};
    for (int i = 0; i < 5; i++) {
      playSignByLabel(String(demoSeq[i]));
      delay(1100);
    }
  } else if (line.startsWith("#")) {
    parseHashCommand(line);
  } else if (line.indexOf(',') != -1) {
    parseCsvCommand(line);
  } else {
    int start = 0;
    while (start < (int)line.length()) {
      int sp = line.indexOf(' ', start);
      if (sp == -1)
        sp = line.length();
      String token = line.substring(start, sp);
      token.trim();
      if (token.length() > 0) {
        playSignByLabel(token);
        if (sp < (int)line.length())
          delay(900);
      }
      start = sp + 1;
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 6; i++) {
    servos[i].attach(SERVO_PINS[i]);
  }
  setFingerBends(0, 0, 0, 0, 0, 90);

#if HAS_UDP_WIFI
  // 本体に保存済みの Wi-Fi 設定で自動接続
  WiFi.begin();
  udp.begin(UDP_PORT);
#endif

  Serial.println("uHand Ready!");
}

void loop() {
  // 1. シリアル (USB / uHand Wi-Fi拡張モジュール) からの受信
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    handleCommand(line);
  }

  // 2. UDP パケットからの受信
#if HAS_UDP_WIFI
  int packetSize = udp.parsePacket();
  if (packetSize > 0) {
    int len = udp.read(udpBuffer, sizeof(udpBuffer) - 1);
    if (len > 0) {
      udpBuffer[len] = '\0';
      handleCommand(String(udpBuffer));
    }
  }
#endif
}
