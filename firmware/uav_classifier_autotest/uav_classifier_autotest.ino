/*
 * ESP32 UAV link-state classifier - AUTO TEST version
 * ---------------------------------------------------
 * Reads the test readings stored in uav_test_data.h (made from
 * esp32_test_50.csv by make_test_data_h.py), classifies each one with the
 * model in uav_model.h, and prints ONLY the predicted label, one per line:
 *     NORMAL   or   CONSTRAINED   or   SUSPICIOUS
 *
 * Arduino IDE: Board "ESP32 Dev Module", Serial Monitor 115200 baud.
 * Runs once after every reset - press EN/RST on the board to run it again.
 * After that it also classifies readings typed in the Serial Monitor (line ending "New Line").
 *
 * To test other readings: change the CSV, re-run make_test_data_h.py,
 * and upload again.
 *
 * The on-board LED (GPIO 2 on most ESP32 dev boards) lights up for SUSPICIOUS.
 */

#include "uav_model.h"
#include "uav_test_data.h"

#define LED_PIN 2
#define MAX_LINE 256

static bool isCategorical(const char *name) {
  return strcmp(name, "packet_type") == 0 || strcmp(name, "flight_mode") == 0 ||
         strcmp(name, "gps_status") == 0;
}

static float encodeText(const char *name, char *text) {
  for (char *p = text; *p; p++) *p = toupper(*p);           // case-insensitive
  const char **table;
  int n;
  if (strcmp(name, "packet_type") == 0)      { table = UAV_PACKET_TYPE; n = UAV_N_PACKET_TYPE; }
  else if (strcmp(name, "flight_mode") == 0) { table = UAV_FLIGHT_MODE; n = UAV_N_FLIGHT_MODE; }
  else                                       { table = UAV_GPS_STATUS;  n = UAV_N_GPS_STATUS; }
  int fallback = n - 1;                                      // last entry is UNKNOWN/NONE
  for (int i = 0; i < n; i++) if (strcmp(table[i], "UNKNOWN") == 0) fallback = i;
  return uav_encode(text, table, n, fallback);
}

// Parse "v1,v2,...,vn" into x[]. Returns number of values read.
static int parseLine(char *line, float *x) {
  int count = 0;
  char *tok = strtok(line, ",");
  while (tok && count < UAV_N_FEATURES) {
    while (*tok == ' ') tok++;                               // trim leading spaces
    char *end = tok + strlen(tok) - 1;
    while (end > tok && (*end == ' ' || *end == '\r')) *end-- = '\0';
    const char *name = UAV_FEATURE_NAMES[count];
    x[count] = isCategorical(name) ? encodeText(name, tok) : atof(tok);
    count++;
    tok = strtok(NULL, ",");
  }
  return (tok == NULL) ? count : -1;                         // -1 = too many values
}

static void classify(float *x) {
  float probs[UAV_N_CLASSES];
  int cls = uav_predict(x, probs);
  digitalWrite(LED_PIN, strcmp(uav_label(cls), "SUSPICIOUS") == 0 ? HIGH : LOW);
  Serial.println(uav_label(cls));
}

// Classify one reading typed in the Serial Monitor: 13 comma-separated values per
// line (line ending "New Line"); reply = label only.
static void handleSerialInput() {
  static char line[MAX_LINE];
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line[len] = '\0';
      if (len > 0) {
        float x[UAV_N_FEATURES];
        int n = parseLine(line, x);
        if (n == UAV_N_FEATURES) classify(x);
        else { Serial.print("ERR,expected "); Serial.print(UAV_N_FEATURES); Serial.println(" values"); }
      }
      len = 0;
    } else if (len < MAX_LINE - 1) {
      line[len++] = c;
    } else {
      len = 0;                                  // line too long, drop it
      Serial.println("ERR,line too long");
    }
  }
}

// Wait ms milliseconds, but keep answering typed readings meanwhile
static void waitServingInput(unsigned long ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < ms) { handleSerialInput(); delay(5); }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  waitServingInput(2000);            // give the Serial Monitor time to connect

  char buf[MAX_LINE];
  float x[UAV_N_FEATURES];
  for (int i = 0; i < UAV_N_TEST; i++) {
    strncpy(buf, UAV_TEST_ROWS[i], MAX_LINE - 1);   // parseLine edits the text, so copy it
    buf[MAX_LINE - 1] = '\0';
    if (parseLine(buf, x) == UAV_N_FEATURES) classify(x);
    else Serial.println("ERR");
    waitServingInput(5000);           // one label every 5 s; typed readings answered meanwhile
  }
}

void loop() {
  handleSerialInput();   // after the stored test: answer typed readings
}
