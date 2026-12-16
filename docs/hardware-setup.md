# Hardware Wiring & Firmware Guide

This project uses an **ESP32-S3** microcontroller as both a live telemetry sensor node (`POST /api/reading`) and a compact desktop weather display (`GET /api/forecast`).

---

## Bill of Materials

| Component | Part / Model | Notes |
|---|---|---|
| MCU | ESP32-S3-DevKitC-1 compatible (**N16R8**) | 16 MB Flash, 8 MB Octal PSRAM, CH343P USB-to-UART bridge |
| Display | 2.8" SPI TFT (**ILI9341**, 240 x 320) | 4-wire SPI interface + GPIO backlight control |
| Temp / RH / Pressure | **BME280** (3.3V breakout) | Verify chip ID `0x60` on I2C (`0x76` or `0x77`). *Avoid BMP280, which lacks humidity.* |
| Air Quality (optional) | **SGP30** | I2C address `0x58`. Compensated with BME280 absolute humidity. |

---

## Pin Assignment

### 1. ILI9341 2.8" SPI TFT Display

| TFT Pin | ESP32-S3 Pin | Notes |
|---|---|---|
| `VCC` | `5V` or `3V3` | Check display board regulator (5V if board includes AMS1117 LDO) |
| `GND` | `GND` | Common ground |
| `CS` | `GPIO 10` | SPI Chip Select |
| `RESET` | `GPIO 8` | Hardware Reset |
| `DC` | `GPIO 9` | Data / Command |
| `SDI (MOSI)` | `GPIO 11` | SPI Data Out |
| `SCK` | `GPIO 12` | SPI Clock |
| `LED` | `GPIO 13` | Backlight control (`HIGH` turns screen on) |
| `SDO (MISO)` | Unconnected | Write-only SPI usage |

### 2. I2C Environmental Sensors (BME280 + SGP30 Shared Bus)

| Signal | ESP32-S3 Pin | Sensor Pin | Notes |
|---|---|---|---|
| `SDA` | `GPIO 4` | `SDI` / `SDA` | Shared I2C data line (400 kHz) |
| `SCL` | `GPIO 5` | `SCK` / `SCL` | Shared I2C clock line (400 kHz) |
| `VCC` | `3V3` | `VCC` | **3.3V only** |
| `GND` | `GND` | `GND` | Common ground |
| `BME280 CSB` | `3V3` or floating | Pull-up selects I2C mode | Leave floating if onboard pull-up exists |
| `BME280 SDO` | Floating / GND | Selects `0x76` I2C address | Pull to `3V3` for `0x77` |

> **USB Ports**: ESP32-S3-DevKitC-1 style boards expose two USB Type-C ports (`COM`/`UART` via CH343 vs native `USB-OTG`). Connect **only** the `COM` port when flashing with `CDCOnBoot=default`.

---

## Required Arduino Libraries

Install via Arduino Library Manager or `arduino-cli lib install`:

- `Adafruit ILI9341`
- `Adafruit GFX Library`
- `Adafruit BME280 Library`
- `Adafruit SGP30 Sensor`
- `Adafruit Unified Sensor`
- `ArduinoJson` (v7.x)

---

## Board FQBN (ESP32 Arduino Core 3.x)

```text
esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,CDCOnBoot=default,PartitionScheme=app3M_fat9M_16MB,UploadSpeed=921600
```

> Keeping `CDCOnBoot=default` (disabled) ensures `Serial` routes through the CH343 UART chip on `COM*`. Setting `CDCOnBoot=cdc` diverts `Serial` to the native OTG port and leaves the UART serial monitor blank.

---

## Flashing Firmware

1. Copy `firmware/raincast_terminal/secrets.example.h` to `firmware/raincast_terminal/secrets.h`:
   - Set `WIFI_SSID` and `WIFI_PASS` (2.4 GHz Wi-Fi).
   - Set `API_BASE` to your RainCast server URL (e.g. `https://rain.example.com`).
   - Set `RAIN_TOKEN` to match your server's `RAIN_TOKEN` environment variable.
2. Flash using Arduino IDE or `tools/flash.ps1`:

```powershell
.\tools\flash.ps1 -Port COM4 -Sketch firmware\raincast_terminal -Monitor
```

Step-by-step hardware bring-up diagnostics are also provided under `firmware/examples/` (`01_serial_check` through `09_dashboard`).
