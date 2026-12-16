/*
 * Cloud Forecast JSON Parser -- Next 12 Hours Precipitation Probability
 * ----------------------------------------------------------------------
 * Extends 04_wifi_http by:
 *   1. Synchronizing system clock via NTP
 *   2. Fetching hourly forecasts from Open-Meteo (unixtime timestamps)
 *   3. Parsing probability, temperature, and humidity using ArduinoJson v7
 *   4. Filtering elapsed hours and printing a 12-hour ASCII bar forecast
 */

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <time.h>

// ==================== Configuration ====================
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* LAT = "31.2304";
const char* LON = "121.4737";
// =======================================================

const int HOURS_TO_SHOW = 12;

bool connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  Serial.printf("Connecting to Wi-Fi %s", WIFI_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - t0 > 20000) {
      Serial.println("\n[X] Wi-Fi connection timed out");
      return false;
    }
    delay(400);
    Serial.print(".");
  }
  Serial.printf("\n[OK] IP %s  RSSI %d dBm\n", WiFi.localIP().toString().c_str(), WiFi.RSSI());
  return true;
}

bool syncTime() {
  Serial.print("Syncing NTP time");
  configTime(8 * 3600, 0, "pool.ntp.org", "time.nist.gov");

  uint32_t t0 = millis();
  while (time(nullptr) < 1600000000) {
    if (millis() - t0 > 15000) {
      Serial.println("\n[!] NTP timed out (non-fatal, continuing)");
      return false;
    }
    delay(300);
    Serial.print(".");
  }
  time_t now = time(nullptr);
  struct tm tm;
  localtime_r(&now, &tm);
  Serial.printf("\n[OK] Local time: %04d-%02d-%02d %02d:%02d:%02d\n",
                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                tm.tm_hour, tm.tm_min, tm.tm_sec);
  return true;
}

String fetchForecast() {
  String url = String("https://api.open-meteo.com/v1/forecast?latitude=") + LAT +
               "&longitude=" + LON +
               "&hourly=precipitation_probability,temperature_2m,relative_humidity_2m" +
               "&timeformat=unixtime&forecast_days=1&timezone=Asia%2FShanghai";

  Serial.println("\nFetching hourly forecast...");

  WiFiClientSecure client;
  client.setInsecure();  // For development tests; pin root CA for strict TLS

  HTTPClient http;
  http.setTimeout(15000);
  if (!http.begin(client, url)) {
    Serial.println("[X] HTTP begin failed");
    return "";
  }

  int code = http.GET();
  Serial.printf("HTTP %d\n", code);

  String body;
  if (code == 200) {
    body = http.getString();
    Serial.printf("Received %d bytes\n", body.length());
  } else {
    Serial.printf("[X] Request failed: %s\n", http.errorToString(code).c_str());
  }
  http.end();
  return body;
}

void printForecast(const String& body) {
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, body);
  if (err) {
    Serial.printf("[X] JSON parse error: %s\n", err.c_str());
    return;
  }

  JsonArray times = doc["hourly"]["time"];
  JsonArray probs = doc["hourly"]["precipitation_probability"];
  JsonArray temps = doc["hourly"]["temperature_2m"];
  JsonArray hums  = doc["hourly"]["relative_humidity_2m"];

  if (times.isNull() || probs.isNull()) {
    Serial.println("[X] Response missing expected arrays");
    return;
  }

  time_t now = time(nullptr);

  Serial.println();
  Serial.println("=== Next 12 Hours Forecast ===");
  Serial.println("Hour      Precip%   Temp     RH");
  Serial.println("----------------------------------------");

  int shown = 0;
  int maxProb = -1;
  String maxTime = "";

  for (int i = 0; i < (int)times.size() && shown < HOURS_TO_SHOW; i++) {
    time_t t = (time_t)(times[i].as<long>());
    if (t + 1800 < now) continue;

    struct tm tm;
    localtime_r(&t, &tm);

    int prob = probs[i].isNull() ? -1 : probs[i].as<int>();
    float temp = temps[i].isNull() ? NAN : temps[i].as<float>();
    int hum = hums[i].isNull() ? -1 : hums[i].as<int>();

    char bar[21];
    int fill = (prob < 0) ? 0 : (prob * 20 / 100);
    for (int k = 0; k < 20; k++) bar[k] = (k < fill) ? '#' : ' ';
    bar[20] = '\0';

    Serial.printf("%02d:00      %3d%%    %4.1fC   %3d%%  %s\n",
                  tm.tm_hour, prob, temp, hum, bar);

    if (prob > maxProb) {
      maxProb = prob;
      char buf[8];
      snprintf(buf, sizeof(buf), "%02d:00", tm.tm_hour);
      maxTime = buf;
    }
    shown++;
  }

  Serial.println("----------------------------------------");

  if (maxProb >= 0) {
    Serial.printf("Peak within next %d hours: %d%% at %s\n", shown, maxProb, maxTime.c_str());
    if (maxProb >= 70)      Serial.println("Advisory: High chance of rain; carry an umbrella.");
    else if (maxProb >= 40) Serial.println("Advisory: Possible rain; monitor conditions.");
    else if (maxProb >= 15) Serial.println("Advisory: Low chance of precipitation.");
    else                    Serial.println("Advisory: Dry conditions expected.");
  } else {
    Serial.println("No valid hourly probability entries found.");
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n========================================");
  Serial.println("       Cloud Forecast JSON Parser");
  Serial.println("========================================");

  if (!connectWiFi()) return;
  syncTime();

  String body = fetchForecast();
  if (body.isEmpty()) {
    Serial.println("[X] No payload received; press RST to retry.");
    return;
  }

  printForecast(body);
  WiFi.disconnect(true);
  Serial.println("\n=== Complete. Press RST to run again ===");
}

void loop() {
  delay(1000);
}
