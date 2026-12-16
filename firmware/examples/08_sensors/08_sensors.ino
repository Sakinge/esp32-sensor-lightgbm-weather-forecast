/*
 * BME280 + SGP30 Dual I2C Sensor Reader
 * ----------------------------------------------------------------------
 * BME280 : Temperature, Relative Humidity, Barometric Pressure
 * SGP30  : eCO2 and TVOC (compensated using BME280 absolute humidity)
 *
 * Shared I2C Bus (3.3V only): SDA -> GPIO 4, SCL -> GPIO 5
 */

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>
#include <Adafruit_SGP30.h>

#define I2C_SDA 4
#define I2C_SCL 5

Adafruit_BME280 bme;
Adafruit_SGP30 sgp;

bool bmeOk = false;
bool sgpOk = false;
uint32_t startMs = 0;

uint32_t absoluteHumidityMgM3(float tempC, float rhPercent) {
  float e = (rhPercent / 100.0f) * 6.112f *
            expf((17.62f * tempC) / (243.12f + tempC));
  float ah = 216.7f * e / (273.15f + tempC);
  return (uint32_t)(ah * 1000.0f + 0.5f);
}

void scanI2C() {
  Serial.println("Scanning I2C bus...");
  int found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  Found 0x%02X", addr);
      if (addr == 0x76 || addr == 0x77) Serial.print("  <- BME280/BMP280");
      if (addr == 0x58)                 Serial.print("  <- SGP30");
      Serial.println();
      found++;
    }
  }
  if (found == 0) {
    Serial.println("  No devices found; verify wiring and 3.3V supply.");
  }
  Serial.println();
}

uint8_t readChipId(uint8_t addr) {
  Wire.beginTransmission(addr);
  Wire.write(0xD0);
  if (Wire.endTransmission(false) != 0) return 0;
  if (Wire.requestFrom((int)addr, 1) != 1) return 0;
  return Wire.read();
}

void reportChipId() {
  for (uint8_t addr : {0x76, 0x77}) {
    uint8_t id = readChipId(addr);
    if (id == 0 || id == 0xFF) continue;
    Serial.printf("  0x%02X chip ID = 0x%02X  ", addr, id);
    if (id == 0x60)      Serial.println("-> BME280 (includes humidity)");
    else if (id == 0x58) Serial.println("-> BMP280 (no humidity sensor)");
    else                 Serial.println("-> Unknown chip");
  }
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n========================================");
  Serial.println("     BME280 + SGP30 Sensor Reader");
  Serial.println("========================================");

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);
  delay(100);

  scanI2C();
  reportChipId();

  Serial.print("Initializing BME280... ");
  if (bme.begin(0x76, &Wire)) {
    bmeOk = true;
    Serial.println("OK (0x76)");
  } else if (bme.begin(0x77, &Wire)) {
    bmeOk = true;
    Serial.println("OK (0x77)");
  } else {
    Serial.println("FAILED");
  }

  Serial.print("Initializing SGP30...  ");
  if (sgp.begin(&Wire)) {
    sgpOk = true;
    Serial.println("OK (0x58)");
    if (!sgp.IAQinit()) {
      Serial.println("  Warning: IAQinit returned false");
    }
  } else {
    Serial.println("FAILED");
  }

  Serial.println("\nSGP30 warm-up takes ~15s (initial 400 ppm / 0 ppb is normal).");
  Serial.println("--------------------------------------------------------");
  Serial.println("Time   Temp      RH      Pressure       eCO2     TVOC");
  startMs = millis();
}

void loop() {
  if (millis() - startMs < 2000) {
    delay(50);
    return;
  }
  startMs = millis();

  float t = NAN, h = NAN, p = NAN;
  if (bmeOk) {
    t = bme.readTemperature();
    h = bme.readHumidity();
    p = bme.readPressure() / 100.0f;
    if (sgpOk && !isnan(t) && !isnan(h)) {
      sgp.setHumidity(absoluteHumidityMgM3(t, h));
    }
  }

  uint16_t eco2 = 0, tvoc = 0;
  if (sgpOk && sgp.IAQmeasure()) {
    eco2 = sgp.eCO2;
    tvoc = sgp.TVOC;
  }

  Serial.printf("%4lus  ", (unsigned long)(millis() / 1000));
  if (bmeOk && !isnan(t)) {
    Serial.printf("%5.1f C  %5.1f%%  %7.1f hPa  ", t, h, p);
  } else {
    Serial.print("   --      --         --     ");
  }
  if (sgpOk) {
    Serial.printf("%5u ppm  %5u ppb\n", eco2, tvoc);
  } else {
    Serial.println("   --        --");
  }
}
