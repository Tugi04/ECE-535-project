#include <driver/i2s.h>
#include "BluetoothSerial.h"

BluetoothSerial SerialBT;

// Pin Definitions
#define I2S_SD  17  // DOUT
#define I2S_WS  16  // LRCLK
#define I2S_SCK 14  // BCLK

#define I2S_PORT I2S_NUM_0
#define SAMPLE_RATE 16000
#define BUFFER_LEN 256

int32_t sBuffer[BUFFER_LEN];

void setup() {
  Serial.begin(115200);

  // Enable Secure Simple Pairing so macOS accepts the connection
  SerialBT.enableSSP();
  SerialBT.begin("ESP32_Mic");
  Serial.println("Bluetooth SSP started! Pair with 'ESP32_Mic'");

  // 1. Configure I2S driver
  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = BUFFER_LEN,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  // 2. Configure I2S pins
  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  // 3. Install and start I2S driver
  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_zero_dma_buffer(I2S_PORT);
}

void loop() {
  size_t bytesIn = 0;
  esp_err_t result = i2s_read(I2S_PORT, &sBuffer, sizeof(sBuffer), &bytesIn, portMAX_DELAY);

  if (result == ESP_OK && bytesIn > 0) {
    int samplesRead = bytesIn / sizeof(int32_t);
    long sum = 0;

    for (int i = 0; i < samplesRead; i++) {
      int32_t sample24 = sBuffer[i] >> 8;
      sum += abs(sample24);
    }

    int averageAmplitude = sum / samplesRead;

    if (SerialBT.hasClient()) {
      SerialBT.println(averageAmplitude);
    }
  }
}
