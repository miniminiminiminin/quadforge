#define LEMON_VERSION "1.3.1"
#define LEMON_HAVE_LONG_LONG 1

#define _LEMON_CPLEX 1
#define _LEMON_CLP 2
#define _LEMON_GLPK 3
#define _LEMON_SOPLEX 4
#define _LEMON_CBC 5

#ifdef _WIN32
#define LEMON_USE_WIN32_THREADS 1
#else
#define LEMON_USE_PTHREAD 1
#endif
