// Minimal DSKF v1 sensor emitter for Arduino (e.g. Uno + MAX30102 PPG, 2 ch int32 @ 400 Hz).
// Matches `dspk::io::live::sensor` exact 24-byte header + time-major samples + IEEE CRC-32.

#include <Arduino.h>

static const uint8_t  DSKF_MAGIC[4] = {'D', 'S', 'K', 'F'};
static const uint8_t  DSKF_VERSION  = 1;
static const uint8_t  DSKF_I32      = 2; // 1=i16, 2=i32, 3=f16, 4=f32
static const uint16_t CHANNELS      = 2;
static const uint16_t BLOCK_SAMPLES = 20; // 50 ms @ 400 Hz
static const uint16_t FLAG_SRC_TIME = 1;

static uint32_t seq_num = 0;
static int32_t  samples[BLOCK_SAMPLES * CHANNELS];

static uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
  crc = ~crc;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (uint8_t b = 0; b < 8; b++) {
      crc = (crc >> 1) ^ (0xEDB88320UL & (-(int32_t)(crc & 1)));
    }
  }
  return ~crc;
}

static void emit_block(uint64_t source_time_us) {
  uint8_t hdr[24];
  memcpy(hdr, DSKF_MAGIC, 4);
  hdr[4] = DSKF_VERSION;
  hdr[5] = DSKF_I32;
  memcpy(hdr + 6,  &CHANNELS,      2);
  memcpy(hdr + 8,  &seq_num,       4);
  memcpy(hdr + 12, &BLOCK_SAMPLES, 2);
  memcpy(hdr + 14, &FLAG_SRC_TIME, 2);
  memcpy(hdr + 16, &source_time_us, 8);

  const uint8_t* payload = (const uint8_t*)samples;
  const size_t payload_bytes = sizeof(samples);
  uint32_t crc = crc32_update(0, hdr, sizeof(hdr));
  crc = crc32_update(crc, payload, payload_bytes);

  Serial.write(hdr, sizeof(hdr));
  Serial.write(payload, payload_bytes);
  Serial.write((const uint8_t*)&crc, 4);
  seq_num++;
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  uint64_t t0 = (uint64_t)micros();
  for (uint16_t s = 0; s < BLOCK_SAMPLES; s++) {
    // Replace with MAX30102 FIFO read (red, ir)
    samples[s * CHANNELS + 0] = (int32_t)analogRead(A0);
    samples[s * CHANNELS + 1] = (int32_t)analogRead(A1);
    delayMicroseconds(2500); // 400 Hz
  }
  emit_block(t0);
}
