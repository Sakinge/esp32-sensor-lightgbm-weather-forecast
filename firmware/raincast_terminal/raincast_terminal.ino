/*
 * RainCast Terminal -- ESP32-S3 Forecast Display & Telemetry Node
 * ----------------------------------------------------------------------
 * Every 5 minutes:
 *   1. GET  <API_BASE>/api/forecast
 *      Parses current-hour nowcast, next-hour precipitation probability,
 *      phase type, and 5x5 regional wet-grid coverage.
 *   2. POST <API_BASE>/api/reading
 *      Uploads BME280 temperature, humidity, and barometric pressure
 *      with the X-Rain-Token header.
 *
 * Portrait TFT Layout (240x320 ILI9341):
 *   NOW  82%         Current-hour nowcast (model estimate)
 *   1H   74%         Next-hour precipitation probability
 *   SNOW / HIGH      Precipitation phase + snow potential
 *   3.0C 95% 1018hPa Live BME280 sensor readings
 *   eCO2 400ppm      Optional SGP30 indoor/ambient air quality reference
 *
 * Configuration:
 *   Copy secrets.example.h to secrets.h and set Wi-Fi, API_BASE, and RAIN_TOKEN.
 */

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>
#include <Adafruit_SGP30.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <time.h>

#if __has_include("secrets.h")
#include "secrets.h"
#else
#warning "secrets.h not found; compiling with placeholder credentials from secrets.example.h"
#include "secrets.example.h"
#endif

// ==================== Intervals ====================
const uint32_t FETCH_INTERVAL_MS = 5UL * 60UL * 1000UL;   // 5 minutes
const uint32_t POST_INTERVAL_MS  = 5UL * 60UL * 1000UL;   // 5 minutes
// =================================================

// ---------- Pin Mapping ----------
#define TFT_CS   10
#define TFT_DC    9
#define TFT_RST   8
#define TFT_BL   13
#define I2C_SDA   4
#define I2C_SCL   5

Adafruit_ILI9341 tft(TFT_CS, TFT_DC, TFT_RST);
Adafruit_BME280   bme;
Adafruit_SGP30    sgp;

bool bmeOk = false;
bool sgpOk = false;
bool wifiOk = false;
uint32_t nextFetchAt = 0;
uint32_t nextPostAt = 0;
uint32_t lastSensor = 0;
uint32_t lastWifiTry = 0;

// ---------- Forecast State ----------
float nowP = NAN;              // 0..1
float oneHP = NAN;
float rainFrac = NAN;          // 0..1
float nearestKm = NAN;
char  phaseType[8] = "none";   // rain / sleet / snow / none
char  snowPot[8] = "none";     // none / low / mid / high
float wetBulb = NAN;
String targetTime = "";
String updatedAt = "";

// ---------- Sensor State ----------
float sTemp = NAN, sHumi = NAN, sPres = NAN;
uint16_t sEco2 = 0, sTvoc = 0;

// ---------- RGB565 Palette ----------
#define C_BG      0x0000
#define C_BAR     0x18E3
#define C_LABEL   0x8410
#define C_WHITE   0xFFFF
#define C_CYAN    0x07FF
#define C_BLUE    0x5D9F
#define C_AMBER   0xFD20
#define C_SNOW    0xCE79
#define C_GREEN   0x07E0
#define C_RED     0xF800

const int X = 10;

void drawStatic() {
  tft.fillScreen(C_BG);

  tft.fillRect(0, 0, 240, 30, C_BAR);
  tft.setTextColor(C_WHITE, C_BAR);
  tft.setTextSize(2);
  tft.setCursor(X, 7);
  tft.print("RAINCAST");

  tft.setTextSize(1);
  tft.setTextColor(C_LABEL, C_BG);
  tft.setCursor(X, 36);  tft.print("NOW  model estimate");
  tft.setCursor(X, 120); tft.print("NEXT 1 HOUR");
  tft.setCursor(X, 196); tft.print("PHASE");
  tft.setCursor(X, 252); tft.print("BME280");

  tft.drawFastHLine(0, 190, 240, C_BAR);
  tft.drawFastHLine(0, 246, 240, C_BAR);
  tft.drawFastHLine(0, 292, 240, C_BAR);
}

void clearBox(int x, int y, int w, int h) {
  tft.fillRect(x, y, w, h, C_BG);
}

void drawValue(int x, int y, uint8_t size, uint16_t color, const char* text) {
  tft.setTextSize(size);
  tft.setTextColor(color, C_BG);
  tft.setCursor(x, y);
  tft.print(text);
}

// ---------- Wi-Fi & NTP ----------
bool connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("Connecting to Wi-Fi %s", WIFI_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(400);
    Serial.print(".");
  }
  wifiOk = (WiFi.status() == WL_CONNECTED);
  Serial.println(wifiOk ? "\nWi-Fi connected" : "\nWi-Fi FAILED");
  return wifiOk;
}

void syncTime() {
  configTime(8 * 3600, 0, "pool.ntp.org", "time.nist.gov");
  uint32_t t0 = millis();
  while (time(nullptr) < 1600000000 && millis() - t0 < 15000) {
    delay(300);
  }
}

// ---------- Fetch Forecast ----------
bool fetchForecast() {
  if (WiFi.status() != WL_CONNECTED) return false;

  WiFiClientSecure client;
  client.setInsecure();  // Replace with root CA certificate for strict TLS pinning

  HTTPClient http;
  http.setTimeout(12000);
  String url = String(API_BASE) + "/api/forecast";

  if (!http.begin(client, url)) {
    Serial.println("[X] http.begin failed");
    return false;
  }
  int code = http.GET();
  if (code != 200) {
    Serial.printf("[X] forecast HTTP %d\n", code);
    http.end();
    return false;
  }

  String body = http.getString();
  http.end();
  Serial.printf("Forecast payload: %d bytes\n", body.length());

  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, body);
  if (err) {
    Serial.printf("[X] JSON parse error: %s\n", err.c_str());
    return false;
  }

  nowP      = doc["nowcast"]["probability"] | NAN;
  oneHP     = doc["current"]["probability"] | NAN;
  rainFrac  = doc["nowcast"]["rain_fraction"] | NAN;
  nearestKm = doc["nowcast"]["nearest_rain_km"] | NAN;
  wetBulb   = doc["phase"]["wet_bulb"] | NAN;

  const char* pt = doc["phase"]["type"] | "none";
  const char* sp = doc["phase"]["snow_potential"] | "none";
  strncpy(phaseType, pt, sizeof(phaseType) - 1);
  phaseType[sizeof(phaseType) - 1] = '\0';
  strncpy(snowPot, sp, sizeof(snowPot) - 1);
  snowPot[sizeof(snowPot) - 1] = '\0';

  const char* tt = doc["current"]["target_time"] | "";
  const char* ga = doc["generated_at"] | "";
  targetTime = String(tt);
  updatedAt  = String(ga);

  Serial.printf("now=%.1f%% 1h=%.1f%% phase=%s snow_pot=%s\n",
                nowP * 100, oneHP * 100, phaseType, snowPot);
  return true;
}

// ---------- Upload BME280 Telemetry ----------
bool postReading() {
  if (WiFi.status() != WL_CONNECTED) return false;
  if (isnan(sTemp) || isnan(sHumi) || isnan(sPres)) return false;

  char payload[192];
  snprintf(payload, sizeof(payload),
           "{\"temperature\":%.1f,\"humidity\":%.1f,\"pressure\":%.1f,\"source\":\"%s\"}",
           sTemp, sHumi, sPres, DEVICE_SRC);

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient http;
  http.setTimeout(12000);
  String url = String(API_BASE) + "/api/reading";
  if (!http.begin(client, url)) return false;

  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Rain-Token", RAIN_TOKEN);
  int code = http.POST((uint8_t*)payload, strlen(payload));
  http.end();

  Serial.printf("POST reading HTTP %d\n", code);
  return code == 200;
}

// ---------- Render Display ----------
const char* phaseText() {
  if (strcmp(phaseType, "snow") == 0)  return "SNOW";
  if (strcmp(phaseType, "sleet") == 0) return "SLEET";
  if (strcmp(phaseType, "rain") == 0)  return "RAIN";
  return "DRY";
}

const char* potText() {
  if (strcmp(snowPot, "high") == 0) return "HIGH";
  if (strcmp(snowPot, "mid") == 0)  return "MID";
  if (strcmp(snowPot, "low") == 0)  return "LOW";
  return "--";
}

void drawPrediction() {
  char buf[40];

  // Current-hour nowcast
  clearBox(X, 48, 220, 62);
  if (isnan(nowP)) {
    drawValue(X, 48, 4, C_LABEL, "--");
  } else {
    snprintf(buf, sizeof(buf), "%d%%", (int)roundf(nowP * 100));
    uint16_t col = (nowP >= 0.4) ? C_AMBER : (nowP >= 0.2 ? C_CYAN : C_WHITE);
    drawValue(X, 48, 6, col, buf);
  }

  // Next 1 hour
  clearBox(X, 132, 220, 50);
  if (isnan(oneHP)) {
    drawValue(X, 132, 4, C_LABEL, "--");
  } else {
    snprintf(buf, sizeof(buf), "%d%%", (int)roundf(oneHP * 100));
    uint16_t col = (oneHP >= 0.4) ? C_AMBER : (oneHP >= 0.2 ? C_CYAN : C_WHITE);
    drawValue(X, 132, 5, col, buf);
  }

  // Phase + snow potential
  clearBox(X, 204, 220, 38);
  snprintf(buf, sizeof(buf), "%s  %s", phaseText(), potText());
  uint16_t pcol = C_WHITE;
  if (strcmp(phaseType, "snow") == 0) pcol = C_SNOW;
  else if (strcmp(phaseType, "sleet") == 0) pcol = C_AMBER;
  else if (strcmp(phaseType, "rain") == 0) pcol = C_CYAN;
  drawValue(X, 206, 2, pcol, buf);

  if (!isnan(wetBulb)) {
    snprintf(buf, sizeof(buf), "wet bulb %.1fC", wetBulb);
    drawValue(X, 226, 1, C_LABEL, buf);
  }

  if (targetTime.length() >= 16) {
    snprintf(buf, sizeof(buf), "target %s", targetTime.substring(11, 16).c_str());
    drawValue(150, 36, 1, C_LABEL, buf);
  }
}

void drawSensor() {
  char buf[48];

  clearBox(X, 256, 220, 34);
  if (bmeOk && !isnan(sTemp)) {
    snprintf(buf, sizeof(buf), "%.1fC  %.0f%%  %.0fhPa", sTemp, sHumi, sPres);
    drawValue(X, 258, 2, C_GREEN, buf);
  } else {
    drawValue(X, 258, 2, C_RED, "NO BME280");
  }

  clearBox(X, 296, 220, 12);
  if (sgpOk && sEco2 > 0) {
    snprintf(buf, sizeof(buf), "eCO2 %uppm  TVOC %uppb", sEco2, sTvoc);
    drawValue(X, 298, 1, C_LABEL, buf);
  } else {
    drawValue(X, 298, 1, C_LABEL, wifiOk ? "Wi-Fi OK" : "NO WIFI");
  }
}

void drawFooter() {
  char buf[48];
  clearBox(0, 310, 240, 10);
  if (updatedAt.length() >= 16) {
    snprintf(buf, sizeof(buf), "upd %s  -%d dBm",
             updatedAt.substring(11, 16).c_str(), (int)abs(WiFi.RSSI()));
    drawValue(X, 311, 1, C_LABEL, buf);
  }
}

void readSensors() {
  if (bmeOk) {
    sTemp = bme.readTemperature();
    sHumi = bme.readHumidity();
    sPres = bme.readPressure() / 100.0f;
  }
  if (sgpOk && sgp.IAQmeasure()) {
    sEco2 = sgp.eCO2;
    sTvoc = sgp.TVOC;
  }
}

// ---------- Setup & Loop ----------
void setup() {
  Serial.begin(115200);
  delay(400);

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  tft.begin(40000000);
  tft.setRotation(0);
  drawStatic();

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);

  Serial.println("\n=== RainCast terminal ===");

  bmeOk = bme.begin(0x76, &Wire);
  Serial.println(bmeOk ? "BME280 OK" : "BME280 missing");

  sgpOk = sgp.begin(&Wire);
  if (sgpOk) sgp.IAQinit();
  Serial.println(sgpOk ? "SGP30 OK" : "SGP30 missing");

  if (!connectWiFi()) {
    drawValue(X, 48, 4, C_RED, "NO WIFI");
    wifiOk = false;
  } else {
    syncTime();
    bool fetchOk = fetchForecast();
    if (fetchOk) {
      drawPrediction();
      drawFooter();
    }
    nextFetchAt = millis() + (fetchOk ? FETCH_INTERVAL_MS : 60000);

    readSensors();
    bool postOk = postReading();
    nextPostAt = millis() + (postOk ? POST_INTERVAL_MS : 60000);
  }
  drawSensor();
}

void loop() {
  uint32_t now = millis();

  // Periodic serial heartbeat
  static uint32_t lastBeat = 0;
  if (now - lastBeat > 30000) {
    lastBeat = now;
    Serial.printf("alive now=%.0f%% 1h=%.0f%% phase=%s T=%.1f H=%.0f P=%.0f wifi=%d\n",
                  isnan(nowP) ? -1 : nowP * 100,
                  isnan(oneHP) ? -1 : oneHP * 100,
                  phaseType, sTemp, sHumi, sPres, (int)wifiOk);
  }

  // Automatic Wi-Fi reconnect
  if (WiFi.status() != WL_CONNECTED && now - lastWifiTry > 30000) {
    lastWifiTry = now;
    wifiOk = connectWiFi();
  }

  // Sample sensors every 2 seconds, refresh display every 10 seconds
  if (now - lastSensor > 2000) {
    lastSensor = now;
    readSensors();
    static uint32_t lastDraw = 0;
    if (now - lastDraw > 10000) {
      lastDraw = now;
      drawSensor();
    }
  }

  // Refresh forecast every 5 minutes (retry in 60s on failure)
  if (wifiOk && (int32_t)(now - nextFetchAt) >= 0) {
    bool ok = fetchForecast();
    if (ok) {
      drawPrediction();
      drawFooter();
    }
    nextFetchAt = millis() + (ok ? FETCH_INTERVAL_MS : 60000);
  }

  // Upload telemetry every 5 minutes (retry in 60s on failure)
  if (wifiOk && (int32_t)(now - nextPostAt) >= 0) {
    readSensors();
    bool ok = postReading();
    if (!ok) Serial.println("[!] post failed, retry in 60s");
    nextPostAt = millis() + (ok ? POST_INTERVAL_MS : 60000);
  }

  delay(50);
}
