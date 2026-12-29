/***************************************************************************
        Copyright (C) 2002-2026 Kentaro Kitagawa
                           kitag@issp.u-tokyo.ac.jp

        This program is free software; you can redistribute it and/or
        modify it under the terms of the GNU General Public
        License as published by the Free Software Foundation; either
        version 2 of the License, or (at your option) any later version.

        You should have received a copy of the GNU General
        Public License and a list of authors along with this program;
        see the files COPYING and AUTHORS.
***************************************************************************/
#ifndef NI4882_DLL_H_
#define NI4882_DLL_H_

//! What XNIGPIBPort uses of NI-488.2 on Windows, found in NI4882.DLL at run
//! time; for gpib.cpp only.
//! Not NI's <ni4882.h>: a build on a PC without NI-488.2 then left all of it out
//! and nobody was told -- 9.2 went out like that, and could open no adapter that
//! NI's own driver holds.  Numbers and types were compared with
//! those of NI's header.

#include <cstddef>

namespace {

typedef short Addr4882_t;
constexpr Addr4882_t NOADDR = -1;

//! ibsta
enum : unsigned int {
    DCAS = 0x1, DTAS = 0x2, LACS = 0x4, TACS = 0x8, ATN = 0x10, CIC = 0x20,
    REM = 0x40, LOK = 0x80, CMPL = 0x100, RQS = 0x800, SRQI = 0x1000,
    END = 0x2000, TIMO = 0x4000, ERR = 0x8000
};
//! iberr
enum : unsigned int {
    EDVR = 0, ECIC = 1, ENOL = 2, EADR = 3, EARG = 4, ESAC = 5, EABO = 6,
    ENEB = 7, EDMA = 8, EOIP = 10, ECAP = 11, EFSO = 12, EBUS = 14, ESTB = 15,
    ESRQ = 16, ETAB = 20
};
enum {T3s = 12}; //!< timeout of ibdev()
enum {IbcEOS = 0x25}; //!< option of ibconfig()

void (__stdcall *EnableRemote)(int, const Addr4882_t *);
void (__stdcall *SendIFC)(int);
unsigned int (__stdcall *ThreadIbsta)();
unsigned int (__stdcall *ThreadIberr)();
unsigned int (__stdcall *ThreadIbcntl)(); //!< "ThreadIbcnt" in the DLL.
unsigned int (__stdcall *ibclr)(int);
unsigned int (__stdcall *ibconfig)(int, int, int);
int (__stdcall *ibdev)(int, int, int, int, int, int);
unsigned int (__stdcall *ibonl)(int, int);
unsigned int (__stdcall *ibrd)(int, void *, size_t);
unsigned int (__stdcall *ibrsp)(int, char *);
unsigned int (__stdcall *ibwrt)(int, const void *, size_t);

//! No function of the DLL, but a macro of NI's header.
inline unsigned int ibeos(int ud, int v) {return ibconfig(ud, IbcEOS, v);}

//! \return 0, or Windows' error code: ERROR_MOD_NOT_FOUND if there is no NI-488.2
//! on this PC; others, e.g. ERROR_DLL_INIT_FAILED until the PC is restarted after
//! its installation, if there is one that does not work.
unsigned long load_ni4882dll();
unsigned long ni4882dll_error() {
    static const unsigned long s_error = load_ni4882dll(); //stays loaded.
    return s_error;
}

} // namespace

#endif /*NI4882_DLL_H_*/
