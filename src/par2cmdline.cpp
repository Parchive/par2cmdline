//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2003 Peter Brian Clements
//  Copyright (c) 2019 Michael D. Nahas
//
//  par2cmdline is free software; you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation; either version 2 of the License, or
//  (at your option) any later version.
//
//  par2cmdline is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

#include <par2/cli.h>

#include <iostream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#else
#include <pthread.h>
#include <signal.h>
#include <thread>
#endif

#ifdef _MSC_VER
#ifdef _DEBUG
#include <crtdbg.h>
#endif
#endif

#ifdef PAR2_SUPPLIED_BACKENDS

// Defined by the target PAR2_BACKENDS names
par2::Backends SuppliedBackends(void);

#else

static par2::Backends SuppliedBackends(void)
{
  return par2::Backends();
}

#endif

#ifdef _WIN32

// The first Ctrl+C or Ctrl+Break cancels the work, and the next ends the
// process
static BOOL WINAPI OnControl(DWORD type)
{
  static std::atomic<bool> cancelled(false);

  if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT)
    return FALSE;

  return !cancelled.exchange(true) && par2::cancel() ? TRUE : FALSE;
}

#else

// The first SIGINT or SIGTERM cancels the work, and the next ends the process
// as the signal does
static void HandleSignals(void)
{
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &signals, 0);

  std::thread([signals] {
    int sig = 0;
    sigwait(&signals, &sig);
    if (par2::cancel())
      sigwait(&signals, &sig);

    sigset_t unblock;
    sigemptyset(&unblock);
    sigaddset(&unblock, sig);
    signal(sig, SIG_DFL);
    pthread_sigmask(SIG_UNBLOCK, &unblock, 0);
    raise(sig);
  }).detach();
}

#endif

#ifdef _WIN32

int wmain(int argc, wchar_t* wargv[])

#else

int main(int argc, char* argv[])

#endif
{
#ifdef _MSC_VER
  // Memory leak checking
  _CrtSetDbgFlag(_CrtSetDbgFlag(_CRTDBG_REPORT_FLAG) | _CRTDBG_ALLOC_MEM_DF | /*_CRTDBG_CHECK_CRT_DF | */_CRTDBG_DELAY_FREE_MEM_DF | _CRTDBG_LEAK_CHECK_DF);
#endif

#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCtrlHandler(OnControl, TRUE);
#else
  HandleSignals();
#endif

  // We only output using C++ iostreams
  std::ios::sync_with_stdio(false);

#ifdef _WIN32
  return par2::run(argc, wargv, std::cout, std::cerr, SuppliedBackends());
#else
  return par2::run(argc, argv, std::cout, std::cerr, SuppliedBackends());
#endif
}
