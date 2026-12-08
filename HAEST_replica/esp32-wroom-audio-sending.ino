#include <WiFi.h>
#include <WiFiUdp.h>
#include <driver/i2s.h>
#include "esp_timer.h"

// ---------------- CHANGE THESE ----------------
const char* WIFI_SSID = "Free wifi";
const char* WIFI_PASS = "123456789";
const IPAddress LAPTOP_IP(172, 31, 27, 18);   // Your laptop's IPv4 from ipconfig 172.31.27.18
const uint16_t UDP_PORT = 5000;
#define BOARD_ID 2                            // 0 = nRF52 DK, 1 = SparkFun ESP32, 2 = ESP32 WROOM
// ----------------------------------------------

// SparkFun IoT RedBoard ESP32 I2S pins
#define I2S_BCLK 18
#define I2S_WSEL 19
#define I2S_DOUT 21
#define I2S_PORT I2S_NUM_0

#define SAMPLE_RATE      16000
#define FRAMES_PER_BLOCK 512                  // 512 mono samples = 32 ms at 16 kHz
#define DECIMATION       8
#define SAMPLES_PER_PKT  (FRAMES_PER_BLOCK / DECIMATION)  // 64 samples = 2 kHz

// Exact 265-byte binary layout matching nRF52 DK + haest_udp_visualizer.py
struct __attribute__((packed)) HaestUdpPkt {
  uint8_t  board_id;
  uint64_t timestamp_us;
  int32_t  samples[SAMPLES_PER_PKT];
};

WiFiUDP udp;
static int32_t dma_buffer[FRAMES_PER_BLOCK];
static HaestUdpPkt pkt;

void setup() {
  Serial.begin(115200);
  delay(300);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // Prevents 10-100+ ms Wi-Fi power-save bursts
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
  }
  Serial.printf("\nConnected. ESP32 IP: %s\n", WiFi.localIP().toString().c_str());

  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = FRAMES_PER_BLOCK,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_BCLK,
    .ws_io_num = I2S_WSEL,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_DOUT
  };

  if (i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL) != ESP_OK ||
      i2s_set_pin(I2S_PORT, &pin_config) != ESP_OK) {
    Serial.println("I2S setup failed - check wiring");
    while (1) delay(1000);
  }
  i2s_zero_dma_buffer(I2S_PORT);

  pkt.board_id = BOARD_ID;
  Serial.printf("Streaming Board %d (265-byte UDP packets) to port %u...\n", BOARD_ID, UDP_PORT);
}

void loop() {
  size_t bytes_read = 0;
  if (i2s_read(I2S_PORT, dma_buffer, sizeof(dma_buffer), &bytes_read, portMAX_DELAY) != ESP_OK) {
    return;
  }

  // Only transmit full 512-sample blocks
  if (bytes_read != sizeof(dma_buffer)) {
    return;
  }

  pkt.timestamp_us = (uint64_t)esp_timer_get_time();

  int out_idx = 0;
  for (int i = 0; i < FRAMES_PER_BLOCK; i += DECIMATION) {
    // 8-sample boxcar anti-aliasing average before 16 kHz -> 2 kHz decimation
    // Shift to signed 24-bit first so summing 8 samples never overflows int32_t
    int32_t acc = 0;
    for (int k = 0; k < DECIMATION; k++) {
      acc += (dma_buffer[i + k] >> 8);
    }
    pkt.samples[out_idx++] = acc / DECIMATION;
  }

  udp.beginPacket(LAPTOP_IP, UDP_PORT);
  udp.write((const uint8_t*)&pkt, sizeof(pkt));
  udp.endPacket();
}
