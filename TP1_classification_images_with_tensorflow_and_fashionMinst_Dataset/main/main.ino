#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/all_ops_resolver.h" // Changed to AllOps
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"

// ================= GLOBALS =================
namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;

  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Increased to 80KB. If AllocateTensors fails, increase this further.
  constexpr int kTensorArenaSize = 80 * 1024;
  uint8_t tensor_arena[kTensorArenaSize];
}

// ================= SETUP =================
void setup() {
  Serial.begin(115200);
  while (!Serial); 
  delay(1000);

  Serial.println("🚀 ESP32 TFLite: Initializing with AllOpsResolver...");

  // Setup Error Reporter
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  // Load Model
  model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter, "❌ Model version mismatch!");
    while (true);
  }

  // Resolver: AllOpsResolver automatically includes SHAPE, STRIDED_SLICE, etc.
  static tflite::AllOpsResolver resolver;

  // Initialize Interpreter
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  // Allocate memory for tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "❌ AllocateTensors() failed! Try increasing kTensorArenaSize.");
    while (true);
  }

  // Map input/output pointers
  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.print("✅ Setup complete. Input type: ");
  Serial.println(input->type);
}

// ================= LOOP =================
void loop() {
  // Fill input buffer (Ensure your model is INT8 quantized)
  for (int i = 0; i < input->bytes; i++) {
    input->data.int8[i] = 0; 
  }

  // Run Inference
  if (interpreter->Invoke() != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "❌ Inference failed!");
    return;
  }

  // Print Results
  Serial.print("📊 Output: ");
  for (int i = 0; i < output->bytes; i++) {
    Serial.print(output->data.int8[i]);
    Serial.print(" ");
  }
  Serial.println();

  delay(2000);
}