# Writes the source that registers the operators one list names (specs/0133 BDG-2): one operator
# per line, by the name its resolver method takes after "Add", with "#" starting a comment. The
# list's name and the SHA-256 of its file go into the image, so a board's information record says
# which operators it carries.
# It also writes the name of every built-in operator the schema knows, so a model refused for an
# operator outside the list is refused by the operator's name.
# Called as: cmake -DLIST=<file> -DSCHEMA=<schema_generated.h> -DOUTPUT=<file.cc> -P operator_list.cmake

cmake_minimum_required(VERSION 3.25)

foreach(required LIST SCHEMA OUTPUT)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "operator_list.cmake needs -D${required}=...")
  endif()
endforeach()

get_filename_component(list_name "${LIST}" NAME_WE)
file(SHA256 "${LIST}" list_digest)
file(STRINGS "${LIST}" lines)
set(registrations "")
set(seen "")
foreach(line IN LISTS lines)
  string(REGEX REPLACE "#.*$" "" line "${line}")
  string(STRIP "${line}" operator)
  if(operator STREQUAL "")
    continue()
  endif()
  if(NOT operator MATCHES "^[A-Z][A-Za-z0-9]*$")
    message(FATAL_ERROR "${LIST}: \"${operator}\" is not an operator name")
  endif()
  if(operator IN_LIST seen)
    message(FATAL_ERROR "${LIST}: ${operator} is listed twice")
  endif()
  list(APPEND seen "${operator}")
  string(APPEND registrations "      resolver.Add${operator}(),\n")
endforeach()
if(registrations STREQUAL "")
  message(FATAL_ERROR "${LIST} names no operator")
endif()

string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," digest_bytes "${list_digest}")

file(READ "${SCHEMA}" schema)
string(FIND "${schema}" "enum BuiltinOperator : int32_t {" enum_start)
if(enum_start EQUAL -1)
  message(FATAL_ERROR "${SCHEMA} has no BuiltinOperator enum")
endif()
string(SUBSTRING "${schema}" ${enum_start} -1 schema)
string(FIND "${schema}" "};" enum_end)
string(SUBSTRING "${schema}" 0 ${enum_end} schema)
string(REGEX MATCHALL "BuiltinOperator_[A-Z0-9_]+ = -?[0-9]+" enum_entries "${schema}")
set(name_cases "")
foreach(entry IN LISTS enum_entries)
  string(REGEX REPLACE "BuiltinOperator_([A-Z0-9_]+) = (-?[0-9]+)" "\\1;\\2" parts "${entry}")
  list(GET parts 0 operator_name)
  list(GET parts 1 operator_code)
  string(APPEND name_cases "    case ${operator_code}:\n      return \"${operator_name}\";\n")
endforeach()
file(WRITE "${OUTPUT}"
  "#include \"operators.h\"\n\n"
  "namespace anet_micro {\n\n"
  "const char kOperatorListName[] = \"${list_name}\";\n"
  "const uint8_t kOperatorListDigest[32] = {${digest_bytes}};\n\n"
  "bool RegisterOperators(OperatorResolver& resolver) {\n"
  "  const AnetRuntimeStatus statuses[] = {\n${registrations}  };\n"
  "  for (const AnetRuntimeStatus status : statuses) {\n"
  "    if (status != kAnetRuntimeOk) {\n"
  "      return false;\n"
  "    }\n"
  "  }\n"
  "  return true;\n"
  "}\n\n"
  "const char* BuiltinOperatorName(int32_t code) {\n"
  "  switch (code) {\n${name_cases}"
  "    default:\n"
  "      return nullptr;\n"
  "  }\n"
  "}\n\n"
  "}  // namespace anet_micro\n")
