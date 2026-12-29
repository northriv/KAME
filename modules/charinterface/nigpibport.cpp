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
// Include NiGpibDriver first — osx_compat.h must not see C++ keywords.
#include "nigpibport.h"
#include "usermode-linux-gpib/NiGpibDriver.h"
#include <cerrno>

/* -----------------------------------------------------------------------
 * XNIUsermodeGPIBBoardPort
 * ----------------------------------------------------------------------- */

XNIUsermodeGPIBBoardPort::XNIUsermodeGPIBBoardPort(XCharInterface *intf)
    : XPort(intf) {}

XNIUsermodeGPIBBoardPort::~XNIUsermodeGPIBBoardPort() = default; //NiGpibDriver destructor runs here

NiGpibDriver &XNIUsermodeGPIBBoardPort::driver() {
    assert(m_drv);
    return *m_drv;
}

shared_ptr<XPort>
XNIUsermodeGPIBBoardPort::open(const XCharInterface *intf) {
    Snapshot shot( *intf);
    // `port` is reinterpreted as the *adapter index* — 0 = first NI
    // USB-GPIB adapter on the bus, 1 = second, etc.  Multi-controller
    // support (usermode-linux-gpib commit f7385e0) lets KAME bind
    // each XNIUsermodeGPIBBoardPort to a specific physical adapter
    // when more than one is plugged in.  The board's own GPIB primary
    // address (`board_pad`) is hardcoded to 0 — the controller-side
    // PAD is virtually never changed in practice for NI USB-GPIB.
    // Existing .kam files with `port = "0"` keep their previous
    // behaviour (= first adapter).
    m_drv = std::make_unique<NiGpibDriver>(
        0 /*board controller GPIB address — always 0 for NI USB-GPIB*/,
        3000000 /*3 s timeout*/,
        atoi(shot[ *intf->port()].to_str().c_str())
            /*adapter index: 0 = first NI USB-GPIB, 1 = second, …*/);
    if(!m_drv->open()) {
        //The driver's own reason, which used to reach stderr only.  errno is
        //cleared because XKameError appends it, and the driver never sets it:
        //what it held was an unrelated call's ("Invalid argument", 2026-10-17).
        XString msg = i18n("NI USB-GPIB: ");
        msg += m_drv->lastError();
#ifdef _WIN32
        //\sa createGPIBPort()
        msg += XString(i18n(" (NI4882.DLL of NI-488.2 was not found, so that KAME's own driver was used. It needs the adapter bound to WinUSB.)"));
#endif
        errno = 0;
        throw XInterface::XCommError(msg, __FILE__, __LINE__);
    }
    try {
        m_drv->interfaceClear();
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
    return shared_from_this();
}

/* -----------------------------------------------------------------------
 * XNIUsermodeGPIBPort helpers
 * ----------------------------------------------------------------------- */

static int gpibAddr(XCharInterface *intf) {
    return (int)(int)Snapshot(*intf)[ *intf->address()];
}

/* -----------------------------------------------------------------------
 * XNIUsermodeGPIBPort
 * ----------------------------------------------------------------------- */

shared_ptr<XPort>
XNIUsermodeGPIBPort::open(const XCharInterface *pInterface) {
    auto p = static_pointer_cast<XNIUsermodeGPIBPort>(
        XAddressedPort<XNIUsermodeGPIBBoardPort>::open(pInterface));
    XScopedLock<XNIUsermodeGPIBPort> lock(*p);
    try {
        p->driver().deviceClear(gpibAddr(const_cast<XCharInterface *>(pInterface)));
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
    return p;
}

// Wait for SRQ using cheap line_status checks, then do a full serial poll
// to read the STB.  Returns the STB, or 0 if SRQ never asserted within timeout.
// timeout_ms==0 means a single non-blocking check.
static uint8_t waitSRQThenSPoll(NiGpibDriver &drv, int addr,
                                 int wait_before_ms, unsigned int timeout_ms)
{
    if(wait_before_ms)
        msecsleep(wait_before_ms);
    // Poll cheaply (one USB round-trip) until SRQ is asserted or time expires.
    const unsigned int poll_interval_ms = 5;
    unsigned int elapsed = 0;
    while(!drv.checkSRQ()) {
        if(elapsed >= timeout_ms) return 0; // timed out, no SRQ
        msecsleep(poll_interval_ms);
        elapsed += poll_interval_ms;
    }
    return drv.serialPoll(addr);
}

void XNIUsermodeGPIBPort::spollBeforeWrite(XCharInterface *intf) {
    if(!intf->gpibUseSerialPollOnWrite() || !intf->gpibMAVbit()) return;
    int addr = gpibAddr(intf);
    try {
        for(int i = 0; ; i++) {
            if(i > 10) {
                throw XInterface::XCommError(
                    i18n("too many spoll timeouts"), __FILE__, __LINE__);
            }
            // // Single non-blocking SRQ check (timeout=0) — don't wait for the device.
            // uint8_t stb;
            // stb = waitSRQThenSPoll(driver(), addr, intf->gpibWaitBeforeSPoll(), 0);

            if(intf->gpibWaitBeforeSPoll()) {
                ScopedUnlock unlock( *this);
                msecsleep(intf->gpibWaitBeforeSPoll());
            }
            uint8_t stb = driver().serialPoll(addr);
            if(stb & intf->gpibMAVbit()) {
                //MAV detected
                if(i < 2) {
                    ScopedUnlock unlock( *this);
                    msecsleep(5*i + 5);
                    continue;
                }
                gErrPrint(i18n("ibrd before ibwrt asserted"));
                // clear device's buffer
                msecsleep(40);
                if(intf->gpibNoEOI() && !intf->eos().empty())
                    //Device doesn't assert EOI; use EOS as read terminator. (e.g. Oxford).
                    driver().readEOS(addr, intf->eos().back());
                else
                    driver().read(addr);
                break;
            }
            break;
        }
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}

void XNIUsermodeGPIBPort::spollBeforeRead(XCharInterface *intf) {
    if(!intf->gpibUseSerialPollOnRead() || !intf->gpibMAVbit()) return;
    int addr = gpibAddr(intf);
    try {
        for(int i = 0; ; i++) {
            if(i > 50) {
                throw XInterface::XCommError(
                    i18n("too many spoll timeouts"), __FILE__, __LINE__);
            }
            // Single non-blocking SRQ check. If SRQ is already asserted, confirm MAV
            // via serial poll; if not, fall straight through to read() (which blocks
            // until the device drives EOI or the board timeout fires).
            // uint8_t stb = waitSRQThenSPoll(driver(), addr, intf->gpibWaitBeforeSPoll(), 0);

            if(intf->gpibWaitBeforeSPoll()) {
                ScopedUnlock unlock( *this);
                msecsleep(intf->gpibWaitBeforeSPoll());
            }
            uint8_t stb = driver().serialPoll(addr);
            if((stb & intf->gpibMAVbit()) == 0) {
//                gWarnPrint(i18n("SRQ asserted but MAV not set"));
                //MAV isn't detected
                ScopedUnlock unlock( *this);
                msecsleep(10 * i + 10);
                continue;
            }
            break;
        }
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}

void XNIUsermodeGPIBPort::sendTo(XCharInterface *intf, const char *str) {
    spollBeforeWrite(intf);
    if(intf->gpibWaitBeforeWrite()) {
        ScopedUnlock unlock( *this);
        msecsleep(intf->gpibWaitBeforeWrite());
    }
    int addr = gpibAddr(intf);
    const char *term = (intf->gpibNoEOI() && !intf->eos().empty())
                       ? intf->eos().c_str() : ""; //empty term → assert EOI
    try {
        driver().send(addr, std::string(str), term);
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}

void XNIUsermodeGPIBPort::writeTo(XCharInterface *intf, const char *sendbuf, int size) {
    spollBeforeWrite(intf);
    if(intf->gpibWaitBeforeWrite()) {
        ScopedUnlock unlock( *this);
        msecsleep(intf->gpibWaitBeforeWrite());
    }
    int addr = gpibAddr(intf);
    try {
        driver().send(addr, std::string(sendbuf, size), ""); //assert EOI for raw writes
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}

void XNIUsermodeGPIBPort::receiveFrom(XCharInterface *intf) {
    spollBeforeRead(intf);
    try {
        if(intf->gpibWaitBeforeRead()) {
            ScopedUnlock unlock( *this);
            msecsleep(intf->gpibWaitBeforeRead());
        }
        int addr = gpibAddr(intf);
        std::string response;
        if(intf->gpibNoEOI() && !intf->eos().empty())
            //Device doesn't assert EOI; use EOS as read terminator. (e.g. Oxford).
            response = driver().readEOS(addr, intf->eos().back());
        else
            response = driver().read(addr); //EOI termination
        auto &buf = buffer();
        buf.assign(response.begin(), response.end());
        buf.push_back('\0');
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}

void XNIUsermodeGPIBPort::receiveFrom(XCharInterface *intf, unsigned int length) {
    spollBeforeRead(intf);
    try {
        if(intf->gpibWaitBeforeRead()) {
            ScopedUnlock unlock( *this);
            msecsleep(intf->gpibWaitBeforeRead());
        }
        int addr = gpibAddr(intf);
        std::string response;
        response = driver().read(addr, length);
        auto &buf = buffer();
        buf.assign(response.begin(), response.end());
    }
    catch(const std::exception &e) {
        throw XInterface::XCommError(e.what(), __FILE__, __LINE__);
    }
}
