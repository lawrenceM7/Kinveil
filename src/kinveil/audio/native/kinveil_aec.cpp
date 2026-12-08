#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <api/audio/audio_processing.h>
#include <api/audio/builtin_audio_processing_builder.h>
#include <api/environment/environment_factory.h>

#if defined(_WIN32)
#define KINVEIL_EXPORT __declspec(dllexport)
#else
#define KINVEIL_EXPORT __attribute__((visibility("default")))
#endif

namespace {

struct KinveilAec {
  explicit KinveilAec(int sample_rate_hz)
      : sample_rate(sample_rate_hz), stream(sample_rate_hz, 1) {
    webrtc::AudioProcessing::Config config;
    config.echo_canceller.enabled = true;
    config.high_pass_filter.enabled = true;
    apm = webrtc::BuiltinAudioProcessingBuilder(config).Build(
        webrtc::CreateEnvironment());
  }

  int sample_rate;
  webrtc::StreamConfig stream;
  webrtc::scoped_refptr<webrtc::AudioProcessing> apm;
};

bool ValidFrame(const KinveilAec* state, std::size_t frames) {
  return state != nullptr && state->apm != nullptr &&
         frames == static_cast<std::size_t>(state->sample_rate / 100);
}

}  // namespace

extern "C" {

KINVEIL_EXPORT void* kinveil_aec_create(int sample_rate_hz) {
  if (sample_rate_hz != 16000 && sample_rate_hz != 32000 &&
      sample_rate_hz != 48000) {
    return nullptr;
  }
  try {
    auto state = std::make_unique<KinveilAec>(sample_rate_hz);
    if (state->apm == nullptr) {
      return nullptr;
    }
    return state.release();
  } catch (...) {
    return nullptr;
  }
}

KINVEIL_EXPORT void kinveil_aec_destroy(void* handle) {
  delete static_cast<KinveilAec*>(handle);
}

KINVEIL_EXPORT int kinveil_aec_process_render(void* handle,
                                               const int16_t* samples,
                                               std::size_t frames) {
  auto* state = static_cast<KinveilAec*>(handle);
  if (!ValidFrame(state, frames) || samples == nullptr) {
    return -1;
  }
  std::vector<int16_t> render(samples, samples + frames);
  return state->apm->ProcessReverseStream(render.data(), state->stream,
                                          state->stream, render.data());
}

KINVEIL_EXPORT int kinveil_aec_process_capture(void* handle, int16_t* samples,
                                                std::size_t frames,
                                                int delay_ms) {
  auto* state = static_cast<KinveilAec*>(handle);
  if (!ValidFrame(state, frames) || samples == nullptr) {
    return -1;
  }
  state->apm->set_stream_delay_ms(delay_ms);
  return state->apm->ProcessStream(samples, state->stream, state->stream,
                                   samples);
}

}  // extern "C"
