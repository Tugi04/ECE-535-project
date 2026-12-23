// =====================================================================
//  Time Sync Project - ESP32 edge device
//  Flash this SAME file on both ESP32s. Only change BOARD_ID.
//
//  What it does:
//   1. Listens to the I2S mic and timestamps sharp sounds (claps/clicks)
//   2. Answers pings from the laptop (for network delay)
//   3. Ground-truth wire: board A toggles pin 25 every 3 s, board B timestamps it
//   4. Sends a "hello" every 2 s so the laptop learns this board's IP
//
//  Every timestamp comes from ONE clock: esp_timer_get_time() (microseconds).
// =====================================================================

#include <WiFi.h>
#include <WiFiUdp.h>
#include <driver/i2s.h>
#include "esp_timer.h"

// ---------------------- CHANGE THESE ----------------------
#define BOARD_ID 0      // 0 = board A, 1 = board B

// Hotspot name. Don't worry about the apostrophe: the code scans for nearby
// networks and matches the name with ' or ’ and ignoring spaces/capitals.
const char* WIFI_SSID = "Yogie's iPhone";
const char* WIFI_PASS = "osayogie";

// Your Mac's IP on the hotspot.
// The iPhone gives Macs a useless 192.0.0.2 address, so the Mac is set BY HAND to
// 172.20.10.12 (System Settings > Wi-Fi > Details > TCP/IP > Configure IPv4: Manually,
// IP 172.20.10.12, Subnet Mask 255.255.255.240, Router 172.20.10.1).
// The ESP32s get their own 172.20.10.x address from the hotspot automatically.
const IPAddress GATEWAY_IP(172, 20, 10, 12);
// ----------------------------------------------------------

// Ports (must match gateway.py)
const uint16_t PING_PORT  = 5005;
const uint16_t EVENT_PORT = 5006;

// Mic pins (your wiring)
#define I2S_SD      21   // DOUT
#define I2S_WS      19   // LRCLK
#define I2S_SCK     18   // BCLK
#define I2S_PORT    I2S_NUM_0
#define SAMPLE_RATE 16000
#define BUFFER_LEN  256  // 256 samples = 16 ms

// Ground-truth wire: A pin 25 -> B pin 25, and GND -> GND
#define GT_PIN          25
#define GT_PERIOD_US    3000000   // board A toggles every 3 s

// Clap detection tuning (use your mic-check numbers to set these)
#define MIN_THRESH    80000.0f  // ignore anything quieter than this (your quiet peaks were ~40-60k, claps 100k+)
#define THRESH_FACTOR 5.0f      // must also be 5x louder than the background
#define WARMUP_BLOCKS 125       // first ~2 s after boot: only learn the background, no claps
#define LOCKOUT_US    300000    // 300 ms: one clap = one event
#define SHOW_LEVELS   1         // 1 = print loudness once per second (for tuning), 0 = off

// Packet types (must match gateway.py)
#define EV_SOUND 0
#define EV_GPIO  1
#define EV_HELLO 2

struct Event {
  uint8_t  type;
  uint32_t id;
  uint64_t t_us;
  int32_t  value;
};

QueueHandle_t eventQueue;
WiFiUDP pingUdp;
WiFiUDP eventUdp;
static int32_t sBuffer[BUFFER_LEN];
static float actualRate = SAMPLE_RATE;
portMUX_TYPE gtMux = portMUX_INITIALIZER_UNLOCKED;

static inline uint64_t now_us() {
  return (uint64_t)esp_timer_get_time();
}

// Event packet: [type u8][board u8][id u32][t_us u64][value i32] = 18 bytes ("<BBIQi")
void sendEvent(const Event& e) {
  uint8_t pkt[18];
  pkt[0] = e.type;
  pkt[1] = BOARD_ID;
  memcpy(pkt + 2,  &e.id,    4);
  memcpy(pkt + 6,  &e.t_us,  8);
  memcpy(pkt + 14, &e.value, 4);
  eventUdp.beginPacket(GATEWAY_IP, EVENT_PORT);
  eventUdp.write(pkt, sizeof(pkt));
  eventUdp.endPacket();
}

// =====================================================================
// Mic task: find claps, timestamp the exact sample where they start
// =====================================================================
void audioTask(void* arg) {
  float    dc = 0;            // mic's resting level (removed from every sample)
  float    noise = 1000;      // background loudness, learned slowly
  uint64_t lastEventT = 0;
  uint32_t eventId = 0;
  const float usPerSample = 1e6f / actualRate;   // 62.5 us at 16 kHz

  float    secPeak = 0;       // for SHOW_LEVELS
  int      blockCount = 0;
  int      blocksSeen = 0;      // for warm-up

  for (;;) {
    size_t bytesIn = 0;
    if (i2s_read(I2S_PORT, sBuffer, sizeof(sBuffer), &bytesIn, portMAX_DELAY) != ESP_OK
        || bytesIn == 0) {
      continue;
    }

    // i2s_read returns right after the block fills,
    // so this is (about) the time of the LAST sample in the block.
    uint64_t tRead = now_us();
    int n = bytesIn / sizeof(int32_t);
    bool warmingUp = (blocksSeen < WARMUP_BLOCKS);
    if (warmingUp) blocksSeen++;

    for (int i = 0; i < n; i++) {
      float s = (float)(sBuffer[i] >> 8);   // 32-bit slot -> 24-bit audio
      dc += (s - dc) * 0.001f;
      s  -= dc;
      float a = fabsf(s);
      if (a > secPeak) secPeak = a;

      float thresh = max(noise * THRESH_FACTOR, MIN_THRESH);

      if (warmingUp) {
        noise += (a - noise) * 0.01f;    // learn the background fast, ignore claps
        continue;
      }

      if (a > thresh) {
        // time of THIS sample = block end time - (samples after it) x 62.5 us
        uint64_t tSample = tRead - (uint64_t)((n - 1 - i) * usPerSample);
        if (tSample - lastEventT > LOCKOUT_US) {
          Event e = { EV_SOUND, eventId++, tSample, (int32_t)a };
          xQueueSend(eventQueue, &e, 0);
          lastEventT = tSample;
        }
      } else {
        noise += (a - noise) * 0.001f;   // only learn background from quiet samples
      }
    }

#if SHOW_LEVELS
    if (++blockCount >= (int)(actualRate / BUFFER_LEN)) {   // about once per second
      Serial.printf("level: peak=%.0f  background=%.0f  threshold=%.0f\n",
                    secPeak, noise, max(noise * THRESH_FACTOR, MIN_THRESH));
      secPeak = 0;
      blockCount = 0;
    }
#endif
  }
}

// =====================================================================
// Board B: interrupt on the ground-truth wire
// =====================================================================
#if BOARD_ID == 1
volatile uint32_t gtCount = 0;
void IRAM_ATTR onGtEdge() {
  Event e = { EV_GPIO, gtCount++, (uint64_t)esp_timer_get_time(), 0 };
  BaseType_t woke = pdFALSE;
  xQueueSendFromISR(eventQueue, &e, &woke);
  if (woke) portYIELD_FROM_ISR();
}
#endif

// =====================================================================
// Wi-Fi: find the hotspot by scanning, then connect
// =====================================================================
// Remove apostrophes (' and ’), spaces and capitals so names match either way
String simplify(String s) {
  s.replace("\xE2\x80\x99", "");   // curly ’
  s.replace("'", "");              // straight '
  s.replace(" ", "");
  s.toLowerCase();
  return s;
}

String findHotspot() {
  Serial.println("Scanning for Wi-Fi networks...");
  int n = WiFi.scanNetworks();
  String want = simplify(WIFI_SSID);
  String found = "";
  for (int i = 0; i < n; i++) {
    String name = WiFi.SSID(i);
    Serial.printf("  seen: \"%s\"  (signal %d dBm, channel %d)\n",
                  name.c_str(), WiFi.RSSI(i), WiFi.channel(i));
    if (found == "" && simplify(name) == want) found = name;
  }
  WiFi.scanDelete();
  return found;
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);   // power saving adds random 10-100+ ms delays

  while (true) {
    String ssid = findHotspot();
    if (ssid == "") {
      Serial.println("Hotspot NOT found. On the iPhone: Settings > Personal Hotspot,");
      Serial.println("  turn ON 'Maximize Compatibility' and keep that screen open. Retrying...\n");
      delay(3000);
      continue;
    }

    Serial.printf("Found \"%s\" - connecting", ssid.c_str());
    WiFi.begin(ssid.c_str(), WIFI_PASS);
    for (int i = 0; i < 60 && WiFi.status() != WL_CONNECTED; i++) {   // up to 15 s
      delay(250);
      Serial.print(".");
    }
    if (WiFi.status() == WL_CONNECTED) {
      Serial.printf("\nConnected. My IP: %s\n", WiFi.localIP().toString().c_str());
      return;
    }

    int st = WiFi.status();
    Serial.printf("\nCould not connect (status %d). ", st);
    if (st == WL_CONNECT_FAILED) Serial.println("Probably the WRONG PASSWORD.");
    else                         Serial.println("Retrying...");
    WiFi.disconnect();
    delay(2000);
  }
}

// =====================================================================
// Setup
// =====================================================================
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.printf("\n=== ESP32 board %c ===\n", BOARD_ID == 0 ? 'A' : 'B');

  eventQueue = xQueueCreate(32, sizeof(Event));

  // ---- Wi-Fi ----
  connectWiFi();
  pingUdp.begin(PING_PORT);

  // ---- Ground-truth wire ----
#if BOARD_ID == 0
  pinMode(GT_PIN, OUTPUT);
  digitalWrite(GT_PIN, LOW);
#else
  pinMode(GT_PIN, INPUT_PULLDOWN);
  attachInterrupt(digitalPinToInterrupt(GT_PIN), onGtEdge, CHANGE);
#endif

  // ---- Mic (same settings as your mic check) ----
  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,   // if you only get zeros, try ONLY_RIGHT
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = BUFFER_LEN,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };
  if (i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL) != ESP_OK ||
      i2s_set_pin(I2S_PORT, &pin_config) != ESP_OK) {
    Serial.println("Mic setup FAILED - check wiring");
    while (1) delay(1000);
  }
  i2s_zero_dma_buffer(I2S_PORT);
  actualRate = i2s_get_clk(I2S_PORT);
  Serial.printf("Mic real sample rate: %.2f Hz\n", actualRate);

  // Mic runs in its own task so it never blocks ping replies
  xTaskCreatePinnedToCore(audioTask, "audio", 4096, NULL, 5, NULL, 1);
}

// =====================================================================
// Loop: ping replies, hello, ground-truth toggle, send events
// =====================================================================
void loop() {
  // ---- 1. Ping reply ----
  int len = pingUdp.parsePacket();
  if (len >= 4) {
    uint64_t t2 = now_us();             // stamp as soon as we see it
    uint8_t in[16];
    pingUdp.read(in, sizeof(in));
    uint32_t seq;
    memcpy(&seq, in, 4);

    uint8_t out[20];                     // [seq u32][t2 u64][t3 u64] ("<IQQ")
    memcpy(out, &seq, 4);
    memcpy(out + 4, &t2, 8);
    pingUdp.beginPacket(pingUdp.remoteIP(), pingUdp.remotePort());
    uint64_t t3 = now_us();             // stamp right before sending
    memcpy(out + 12, &t3, 8);
    pingUdp.write(out, sizeof(out));
    pingUdp.endPacket();
  }

  uint64_t now = now_us();

  // ---- 2. Hello every 2 s (so the laptop learns our IP) ----
  static uint64_t nextHello = 0;
  if (now >= nextHello) {
    Event h = { EV_HELLO, 0, now, 0 };
    sendEvent(h);
    nextHello = now + 2000000;
  }

  // ---- 3. Board A: toggle the ground-truth wire ----
#if BOARD_ID == 0
  static uint64_t nextToggle = 5000000;   // start after 5 s
  static bool     level = false;
  static uint32_t gtCount = 0;
  if (now >= nextToggle) {
    level = !level;
    portENTER_CRITICAL(&gtMux);           // nothing can interrupt between stamp and toggle
    uint64_t t = now_us();
    digitalWrite(GT_PIN, level);
    portEXIT_CRITICAL(&gtMux);
    Event g = { EV_GPIO, gtCount++, t, level };
    xQueueSend(eventQueue, &g, 0);
    nextToggle = t + GT_PERIOD_US;
  }
#endif

  // ---- 4. Send any events (claps, ground-truth edges) ----
  Event e;
  while (xQueueReceive(eventQueue, &e, 0) == pdTRUE) {
    sendEvent(e);
    if (e.type == EV_SOUND) {
      Serial.printf("CLAP  id=%u  t=%llu us  peak=%d\n", e.id, e.t_us, e.value);
    }
  }
}
