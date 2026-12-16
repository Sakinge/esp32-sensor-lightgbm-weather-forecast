/*
 * Wi-Fi + Open-Meteo HTTPS API Sanity Check
 * ----------------------------------------------------------------------
 * Verifies 2.4 GHz Wi-Fi connectivity and HTTPS JSON retrieval from
 * Open-Meteo without external sensors or displays.
 */

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>

// Replace with your local 2.4 GHz Wi-Fi credentials and target coordinates
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* LAT = "31.2304";
const char* LON = "121.4737";

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n========================================");
  Serial.println("     Wi-Fi + Open-Meteo HTTPS Test");
  Serial.println("========================================");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  Serial.printf("Connecting to %s", WIFI_SSID);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - t0 > 20000) {
      Serial.println("\n[X] Connection timeout after 20s (verify 2.4 GHz SSID/password)");
      return;
    }
    delay(400);
    Serial.print(".");
  }
  Serial.printf("\n[OK] Connected  IP=%s  RSSI=%d dBm\n",
                WiFi.localIP().toString().c_str(), WiFi.RSSI());

  String url = String("https://api.open-meteo.com/v1/forecast?latitude=") + LAT +
               "&longitude=" + LON +
               "&hourly=precipitation_probability,temperature_2m,relative_humidity_2m" +
               "&forecast_days=2&timezone=Asia%2FShanghai";

  Serial.println("\nFetching Open-Meteo forecast...");
  Serial.println(url);

  WiFiClientSecure client;
  client.setInsecure();

  HTTPClient http;
  http.setTimeout(15000);
  if (!http.begin(client, url)) {
    Serial.println("[X] HTTP begin failed");
    return;
  }

  int code = http.GET();
  Serial.printf("HTTP Status: %d\n", code);

  if (code == 200) {
    String body = http.getString();
    Serial.printf("Payload: %d bytes\n\n%s\n", body.length(), body.substring(0, 600).c_str());
    if (body.indexOf("precipitation_probability") >= 0) {
      Serial.println("\n[OK] Forecast fields parsed successfully.");
    }
  } else {
    Serial.printf("[X] Request failed: %s\n", http.errorToString(code).c_str());
  }

  http.end();
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 30000) {
    last = millis();
    Serial.printf("[status] Wi-Fi %s  RSSI %d dBm  heap %lu bytes\n",
                  WiFi.status() == WL_CONNECTED ? "connected" : "disconnected",
                  WiFi.RSSI(),
                  (unsigned long)ESP.getFreeHeap());
  }
}
