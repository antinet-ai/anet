execute_process(
  COMMAND "${GENERATOR}"
  OUTPUT_VARIABLE generated
  RESULT_VARIABLE generator_status)
if(NOT generator_status EQUAL 0)
  message(FATAL_ERROR "${GENERATOR} exited with ${generator_status}")
endif()
file(READ "${COMMITTED}" committed)
# The committed file is reformatted, so the names, sizes and bytes are compared in order, not the
# text.
set(data_pattern "g_gen_data_[a-z_]+|= [0-9]+|0x[0-9a-fA-F][0-9a-fA-F]")
string(REGEX MATCHALL "${data_pattern}" generated_data "${generated}")
string(REGEX MATCHALL "${data_pattern}" committed_data "${committed}")
list(LENGTH generated_data generated_length)
if(generated_length EQUAL 0)
  message(FATAL_ERROR "${GENERATOR} printed no data")
endif()
if(NOT generated_data STREQUAL committed_data)
  message(FATAL_ERROR "${COMMITTED} differs from what ${GENERATOR} prints; regenerate it")
endif()
