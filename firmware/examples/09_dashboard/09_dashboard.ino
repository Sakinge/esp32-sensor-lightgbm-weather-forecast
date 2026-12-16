/*
 * Local Environment Telemetry Dashboard (BME280 + SGP30 -> 2.8" TFT)
 * ----------------------------------------------------------------------
 * Renders temperature, relative humidity, barometric pressure, eCO2,
 * TVOC, and a color-coded air quality bar directly onto the ILI9341 TFT
 * using selective bounding-box updates to eliminate flicker.
 */

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>
#include <Adafruit_SGP30.h>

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
uint32_t lastUpdate = 0;

#define C_BG      0x0000
#define C_BAR     0x18E3
#define C_LABEL   0x8410
#define C_TEMP    0xFD20
#define C_HUMI    0x07FF
#define C_PRESS   0x07E0
#define C_CO2     0xFFE0
#define C_TVOC    0xF81F

const int X = 10;
const int Y_TEMP_L = 34,  Y_TEMP_V = 46;
const int Y_HUMI_L = 88,  Y_HUMI_V = 100;
const int Y_PRES_L = 142, Y_PRES_V = 154;
const int Y_CO2    = 190;
const int Y_TVOC   = 214;

void drawStatic() {
  tft.fillScreen(C_BG);

  tft.fillRect(0, 0, 240, 30, C_BAR);
  tft.setTextColor(ILI9341_WHITE, C_BAR);
  tft.setTextSize(2);
  tft.setCursor(X, 7);
  tft.print("ENV MONITOR");

  tft.setTextSize(1);
  tft.setTextColor(C_LABEL, C_BG);
  tft.setCursor(X, Y_TEMP_L); tft.print("TEMP  C");
  tft.setCursor(X, Y_HUMI_L); tft.print("HUMI  %");
  tft.setCursor(X, Y_PRES_L); tft.print("PRESSURE  hPa");

  tft.drawRect(X, 240, 220, 16, C_LABEL);
}

void printValue(int x, int y, int w, int h, uint8_t size,
                uint16_t color, const char* text) {
  tft.fillRect(x, y, w, h, C_BG);
  tft.setTextSize(size);
  tft.setTextColor(color, C_BG);
  tft.setCursor(x, y);
  tft.print(text);
}

void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  tft.begin(40000000);
  tft.setRotation(0);
  drawStatic();

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);

  Serial.println("\n=== Environment Monitor Dashboard ===");

  if (bme.begin(0x76, &Wire)) {
    bmeOk = true;
    Serial.println("BME280: OK (0x76)");
  } else {
    Serial.println("BME280: NOT FOUND");
    printValue(X, Y_TEMP_V, 200, 32, 3, ILI9341_RED, "NO SENSOR");
  }

  if (sgp.begin(&Wire)) {
    sgpOk = true;
    sgp.IAQinit();
    Serial.println("SGP30 : OK (0x58)");
  } else {
    Serial.println("SGP30 : NOT FOUND");
  }
}

void loop() {
  if (millis() - lastUpdate < 1000) {
    delay(20);
    return;
  }
  lastUpdate = millis();

  char buf[24];
  float t = NAN, h = NAN, p = NAN;

  if (bmeOk) {
    t = bme.readTemperature();
    h = bme.readHumidity();
    p = bme.readPressure() / 100.0f;

    if (!isnan(t)) {
      snprintf(buf, sizeof(buf), "%5.1f C", t);
      printValue(X, Y_TEMP_V, 220, 34, 4, C_TEMP, buf);
    }
    if (!isnan(h)) {
      snprintf(buf, sizeof(buf), "%5.1f %%", h);
      printValue(X, Y_HUMI_V, 220, 34, 4, C_HUMI, buf);
    }
    if (!isnan(p)) {
      snprintf(buf, sizeof(buf), "%7.1f", p);
      printValue(X, Y_PRES_V, 220, 26, 3, C_PRESS, buf);
    }

    if (sgpOk && !isnan(t) && !isnan(h)) {
      float e  = (h / 100.0f) * 6.112f * expf((17.62f * t) / (243.12f + t));
      float ah = 216.7f * e / (273.15f + t);
      sgp.setHumidity((uint32_t)(ah * 1000.0f + 0.5f));
    }
  }

  uint16_t eco2 = 0, tvoc = 0;
  bool measured = false;
  if (sgpOk) {
    measured = sgp.IAQmeasure();
    if (measured) {
      eco2 = sgp.eCO2;
      tvoc = sgp.TVOC;
    }
  }

  if (!sgpOk) {
    printValue(X, Y_CO2, 220, 20, 2, ILI9341_RED, "NO SGP30");
  } else if (!measured) {
    printValue(X, Y_CO2, 220, 20, 2, C_LABEL, "measuring...");
  } else {
    bool warming = (eco2 == 400 && tvoc == 0);
    snprintf(buf, sizeof(buf), "eCO2 %5u ppm", eco2);
    printValue(X, Y_CO2, 220, 20, 2, warming ? C_LABEL : C_CO2, buf);

    snprintf(buf, sizeof(buf), "TVOC %5u ppb", tvoc);
    printValue(X, Y_TVOC, 220, 20, 2, warming ? C_LABEL : C_TVOC, buf);

    int w = (int)eco2 - 400;
    if (w < 0) w = 0;
    if (w > 1600) w = 1600;
    w = w * 216 / 1600;

    uint16_t barColor = 0x07E0;
    const char* level = "GOOD";
    if (eco2 >= 1500)      { barColor = 0xF800; level = "VERY POOR"; }
    else if (eco2 >= 1000) { barColor = 0xFD20; level = "POOR"; }
    else if (eco2 >= 700)  { barColor = 0xFFE0; level = "FAIR"; }

    tft.fillRect(X + 2, 242, 216, 12, C_BG);
    if (w > 0) tft.fillRect(X + 2, 242, w, 12, barColor);

    printValue(X, 264, 220, 20, 2, warming ? C_LABEL : barColor,
               warming ? "WARMING UP" : level);

    Serial.printf("%.1fC  %.1f%%  %.1fhPa  eCO2=%uppm  TVOC=%uppb%s\n",
                  t, h, p, eco2, tvoc, warming ? "  (warming up)" : "");
  }
}
