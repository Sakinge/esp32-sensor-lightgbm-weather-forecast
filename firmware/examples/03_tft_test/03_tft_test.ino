/*
 * ILI9341 2.8" SPI TFT Bring-Up Test (240x320)
 * ----------------------------------------------------------------------
 * Wiring:
 *   VCC -> 5V (or 3V3), GND -> GND, CS -> GPIO 10, RESET -> GPIO 8,
 *   DC -> GPIO 9, SDI(MOSI) -> GPIO 11, SCK -> GPIO 12, LED -> GPIO 13
 */

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>

#define TFT_CS   10
#define TFT_DC    9
#define TFT_RST   8
#define TFT_BL   13

Adafruit_ILI9341 tft(TFT_CS, TFT_DC, TFT_RST);

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("\n=== ILI9341 TFT Test ===");

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);
  Serial.println("Backlight enabled on GPIO 13");

  tft.begin();
  tft.setRotation(1);
  tft.fillScreen(ILI9341_BLACK);

  tft.fillRect(0,   0, 320, 40, ILI9341_RED);
  tft.fillRect(0,  40, 320, 40, ILI9341_GREEN);
  tft.fillRect(0,  80, 320, 40, ILI9341_BLUE);

  tft.setTextColor(ILI9341_WHITE, ILI9341_BLACK);
  tft.setTextSize(3);
  tft.setCursor(12, 138);
  tft.println("TFT OK");

  tft.setTextSize(2);
  tft.setCursor(12, 176);
  tft.println("2.8\" ILI9341");
  tft.setCursor(12, 202);
  tft.println("240x320 SPI");

  tft.drawCircle(268, 190, 40, ILI9341_YELLOW);
  tft.drawCircle(268, 190, 34, ILI9341_DARKGREY);

  Serial.println("Display render complete.");
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 2000) {
    last = millis();

    tft.fillRect(12, 228, 200, 20, ILI9341_BLACK);
    tft.setTextColor(ILI9341_CYAN, ILI9341_BLACK);
    tft.setTextSize(2);
    tft.setCursor(12, 230);
    tft.printf("uptime %lu s", (unsigned long)(millis() / 1000));

    Serial.printf("[%lu s] TFT refresh OK\n", (unsigned long)(millis() / 1000));
  }
}
