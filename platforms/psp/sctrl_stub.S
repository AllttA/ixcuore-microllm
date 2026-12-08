/* Import of PRO CFW's user-mode launcher (SystemCtrlForUser, SystemControl/exports.exp in procfw).
   NID = first 4 bytes of SHA-1 of the name, little-endian, as psp-build-exports computes it; the same
   rule gives the known 0xBD2F1094 for sceKernelLoadExec. Linked only into the development build
   (make DEV_RETURN=1), used by main.c's return_to_caller when sceKernelLoadExec returns. */
	.set noreorder
#include "pspimport.s"

	IMPORT_START "SystemCtrlForUser",0x40090000
	IMPORT_FUNC  "SystemCtrlForUser",0xABA7F1B0,sctrlKernelLoadExecVSHMs2
