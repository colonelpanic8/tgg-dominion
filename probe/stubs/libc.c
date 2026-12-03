/* Link-time stand-ins for the bionic symbols the probe uses; at run time Android's own
   linker loads the real libc.so from the sandbox's /system. */
void *stdin;
void calloc(void) {}
void fclose(void) {}
void fflush(void) {}
void fgets(void) {}
void fopen(void) {}
void fread(void) {}
void free(void) {}
void fseek(void) {}
void ftell(void) {}
void __libc_init(void) {}
void malloc(void) {}
void memcpy(void) {}
void memset(void) {}
void printf(void) {}
void puts(void) {}
void read(void) {}
void strcmp(void) {}
void strtoul(void) {}
void write(void) {}
