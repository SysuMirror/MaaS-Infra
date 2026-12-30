# MiniCPM-o 5.5 modality plugin workers (vision/audio encoders -> MME1; TTS/Token2Wav).
# Built from the standalone strata-vision project (src/vision/CMakeLists.txt) so it reuses the vendored
# ggml build.  The plugin is a modality adapter: text inference remains strata-q36.
set(OMNI_PLUGIN_DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_library(strata_omni_plugin_core STATIC
  vision.cpp
  audition.cpp
  media_io.cpp
  vision_cuda_stub.cpp
  token2wav/token2wav.cpp
  token2wav/token2wav-impl.cpp
  token2wav/causal-vocoder.cpp
  omni_plugin.cpp
  tts_engine.cpp
)
target_include_directories(strata_omni_plugin_core PRIVATE
  ${OMNI_PLUGIN_DIR}
  ${OMNI_PLUGIN_DIR}/token2wav
  ${LLAMA_DIR}/ggml/include
  ${LLAMA_DIR}/vendor
  ${LLAMA_DIR}/include
)
target_compile_features(strata_omni_plugin_core PRIVATE cxx_std_17)
target_link_libraries(strata_omni_plugin_core PUBLIC ggml)
find_package(Threads REQUIRED)
target_link_libraries(strata_omni_plugin_core PUBLIC Threads::Threads)

add_executable(strata-omni-plugin omni_plugin_main.cpp)
target_link_libraries(strata-omni-plugin PRIVATE strata_omni_plugin_core)
target_compile_features(strata-omni-plugin PRIVATE cxx_std_17)
set_target_properties(strata-omni-plugin PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(UNIX AND NOT APPLE)
  set_target_properties(strata-omni-plugin PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
  target_link_options(strata-omni-plugin PRIVATE -Wl,--enable-new-dtags)
endif()
