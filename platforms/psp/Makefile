# IXCuore MicroLLM for the Sony PSP (PSPSDK, https://github.com/pspdev/pspdev).
#   make            EBOOT.PBP in this folder (psp-config must be on PATH)
#   make DEV_RETURN=1  development build, see below
# Copy EBOOT.PBP to ms0:/PSP/GAME/MICROLLM/ and, optionally, MODEL.BIN and PROMPT.TXT next to it.
TARGET = microllm
VPATH = ../../src
OBJS = main.o lm.o gemv.o tokenizer.o generate.o
INCDIR = ../../include
CFLAGS = -O2 -G0 -std=gnu11 -Wall -Wextra -Werror
LIBS = -lpsppower -lpsprtc -lm
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = IXCuore MicroLLM
BUILD_PRX = 1
PSP_FW_VERSION = 660
# make DEV_RETURN=1: development build that starts the calling app again when done (main.c,
# return_to_caller; needs PRO-type custom firmware for its launcher import).
ifeq ($(DEV_RETURN),1)
OBJS += sctrl_stub.o
CFLAGS += -DMICROLLM_DEV_RETURN
endif
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak

main.o lm.o gemv.o tokenizer.o generate.o: $(wildcard ../../include/microllm/*.h)
