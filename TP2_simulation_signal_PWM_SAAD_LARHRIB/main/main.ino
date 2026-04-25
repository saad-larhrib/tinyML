#include "model.h"

float x_value = 0;
float pie_value = PI;
unsigned char ledPin = 11;

void setup() {
  Serial.begin(9600);
  pinMode(ledPin, OUTPUT);
}

void loop() {

  // Forward
  for(int i = 1; i <= 1000; i++){
    float y = predict(2 * pie_value * i / 1000.0);

    // Normalize from [-1,1] -> [0,255]
    x_value = (y + 1.0) * 127.5;

    x_value = constrain(x_value, 0, 255);

    analogWrite(ledPin, (int)x_value);
    Serial.println(x_value);

    delay(5);
  }

  // Backward
  for(int i = 1000; i >= 1; i--){
    float y = predict(2 * pie_value * i / 1000.0);

    x_value = (y + 1.0) * 127.5;
    x_value = constrain(x_value, 0, 255);

    analogWrite(ledPin, (int)x_value);
    Serial.println(x_value);

    delay(5);
  }
}