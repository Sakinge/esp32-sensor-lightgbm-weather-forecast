/*
 * I2C Bus Scanner
 * ----------------------------------------------------------------------
 * Probes candidate I2C pin pairs to confirm wiring and device addresses.
 *
 * Common sensor addresses:
 *   0x3C / 0x3D  -> OLED (SSD1306 / SH1106)
 *   0x76 / 0x77  -> BME280 / BMP280
 *   0x68         -> MPU6050 / DS3231
 *   0x58         -> SGP30 Air Quality
 */

#include <Wire.h>

static const int PIN_SDA = 4;
static const int PIN_SCL = 5;

struct PinPair { int sda; int scl; };
static const PinPair FALLBACKS[] = {
  {4, 5}, {5, 4},
  {8, 9}, {9, 8},
  {18, 19}, {19, 18},
  {41, 42}, {42, 41},
  {1, 2}, {2, 1},
};
static const int FALLBACK_COUNT = sizeof(FALLBACKS) / sizeof(FALLBACKS[0]);

int scanBus(int sda, int scl) {
  Wire.begin(sda, scl);
  delay(50);

  Serial.printf("\nScanning SDA=GPIO%d  SCL=GPIO%d ...\n", sda, scl);

  int found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  [OK] Found device 0x%02X", addr);
      switch (addr) {
        case 0x3C: case 0x3D: Serial.print("  <- OLED Display"); break;
        case 0x76: case 0x77: Serial.print("  <- BME280 / BMP280"); break;
        case 0x68:            Serial.print("  <- MPU6050 / DS3231"); break;
        case 0x23: case 0x5C: Serial.print("  <- BH1750 Light"); break;
        case 0x58:            Serial.print("  <- SGP30 Air Quality"); break;
        case 0x40:            Serial.print("  <- INA219 / SHT30"); break;
        default: break;
      }
      Serial.println();
      found++;
    }
  }
  Wire.end();
  return found;
}

void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println();
  Serial.println("========================================");
  Serial.println("           I2C Device Scanner");
  Serial.println("========================================");
  Serial.println("Wiring: VCC -> 3V3, GND -> GND, SDA -> SDA, SCL -> SCL");
  Serial.println("WARNING: Use 3.3V logic only; 5V can damage I2C sensors.");

  int found = scanBus(PIN_SDA, PIN_SCL);

  if (found == 0) {
    Serial.println("\nNo device on default pins; probing fallback pairs...");
    for (int i = 0; i < FALLBACK_COUNT; i++) {
      if (FALLBACKS[i].sda == PIN_SDA && FALLBACKS[i].scl == PIN_SCL) continue;
      int n = scanBus(FALLBACKS[i].sda, FALLBACKS[i].scl);
      if (n > 0) {
        found += n;
        Serial.printf("\n>>> Valid bus detected: SDA=GPIO%d SCL=GPIO%d\n",
                      FALLBACKS[i].sda, FALLBACKS[i].scl);
        break;
      }
    }
  }

  Serial.println("\n========================================");
  if (found > 0) {
    Serial.printf("Scan complete: %d device(s) detected\n", found);
  } else {
    Serial.println("No I2C devices found. Verify:");
    Serial.println("  1. 3.3V power & ground continuity");
    Serial.println("  2. SDA / SCL pin order");
    Serial.println("  3. Jumper wire seating");
  }
  Serial.println("========================================");
}

void loop() {
  delay(10000);
  Serial.println("\n--- Rescanning ---");
  scanBus(PIN_SDA, PIN_SCL);
}
