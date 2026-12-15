// src/program/serve_module_smoke.cpp - standalone module link smoke driver.
//
// Linked per module as strata-mod-<name> with the module library wrapped in WHOLE_ARCHIVE, so every
// object of that module must compile and resolve its symbols without the monolithic engine main.
int main() { return 0; }
