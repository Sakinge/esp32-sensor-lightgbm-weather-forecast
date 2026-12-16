/*
 * ESP32-S3 Bring-Up Check
 * ----------------------------------------------------------------------
 * Verifies board hardware, USB serial driver, chip identity, flash/PSRAM,
 * eFuse MAC address, and 2.4 GHz Wi-Fi RF reception.
 *
 * Arduino IDE Settings:
 *   Board: ESP32S3 Dev Module (N16R8: 16MB Flash, OPI PSRAM, USB CDC disabled)
 *   Baud : 115200
 */

#include <WiFi.h>

void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println();
  Serial.println("========================================");
  Serial.println("        ESP32-S3 Bring-Up Check");
  Serial.println("========================================");

  Serial.printf("Chip Model   : %s\n", ESP.getChipModel());
  Serial.printf("Chip Rev     : %d\n", ESP.getChipRevision());
  Serial.printf("CPU Cores    : %d\n", ESP.getChipCores());
  Serial.printf("CPU Freq     : %lu MHz\n", getCpuFrequencyMhz());
  Serial.printf("Flash Size   : %lu MB\n", (unsigned long)(ESP.getFlashChipSize() / (1024UL * 1024UL)));
  Serial.printf("PSRAM        : %s\n", psramFound() ? "Available" : "None");
  Serial.printf("Free Heap    : %lu bytes\n", (unsigned long)ESP.getFreeHeap());
  Serial.printf("SDK Version  : %s\n", ESP.getSdkVersion());

  // Read factory eFuse MAC before Wi-Fi driver initialization
  uint64_t mac = ESP.getEfuseMac();
  Serial.printf("eFuse MAC    : %02X:%02X:%02X:%02X:%02X:%02X\n",
                (uint8_t)(mac >> 40), (uint8_t)(mac >> 32), (uint8_t)(mac >> 24),
                (uint8_t)(mac >> 16), (uint8_t)(mac >> 8),  (uint8_t)mac);

  Serial.println("----------------------------------------");
  Serial.println("Scanning nearby 2.4 GHz Wi-Fi networks...");
  int n = WiFi.scanNetworks();
  if (n <= 0) {
    Serial.println("  No networks found.");
  } else {
    Serial.printf("  Found %d networks (top 5 strongest):\n", n);
    int limit = n < 5 ? n : 5;
    for (int i = 0; i < limit; i++) {
      Serial.printf("    %-24s  %d dBm\n", WiFi.SSID(i).c_str(), WiFi.RSSI(i));
    }
  }
  WiFi.scanDelete();

  Serial.println("========================================");
  Serial.println("Bring-up diagnostics complete.");
  Serial.println("========================================");
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 2000) {
    last = millis();
    Serial.printf("[%lu s] Alive, free heap = %lu bytes\n",
                  (unsigned long)(millis() / 1000),
                  (unsigned long)ESP.getFreeHeap());
  }
}
