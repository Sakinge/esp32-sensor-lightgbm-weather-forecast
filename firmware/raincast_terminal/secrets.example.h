#pragma once

// Copy this file to `secrets.h` (git-ignored) and fill in your credentials
// before flashing `raincast_terminal.ino`.

#define WIFI_SSID  "YOUR_WIFI_SSID"
#define WIFI_PASS  "YOUR_WIFI_PASSWORD"

// Base URL of your deployed RainCast Flask server (without trailing slash)
#define API_BASE   "https://rain.example.com"

// Must match RAIN_TOKEN configured on the RainCast backend
#define RAIN_TOKEN "YOUR_RAIN_TOKEN"

// Station identifier reported in POST /api/reading payloads
#define DEVICE_SRC "esp32-station"
