#pragma once

#include <cstdio>

int lm_build_number(void);

const char * lm_commit(void);
const char * lm_compiler(void);

const char * lm_build_target(void);
const char * lm_build_info(void);

void lm_print_build_info(const char *, FILE * = stderr);
