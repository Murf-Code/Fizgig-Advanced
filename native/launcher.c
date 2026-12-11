/* Small native launcher: resolve relative to the executable, never the shell's cwd.
 * No Python/CUDA bundling, no network access, no dependency changes. */
#ifdef _WIN32
/* Minimal Win32 declarations so clang/lld can reproduce the GUI launcher without an SDK. */
typedef unsigned short W;
typedef unsigned long D;
typedef int B;
typedef void *H;
#define IMPORT __declspec(dllimport)
typedef struct { D cb; W *reserved,*desktop,*title; D x,y,xsize,ysize,xchars,ychars,fill,flags; unsigned short show,cbreserved; unsigned char *reserved2; H in,out,err; } SI;
typedef struct { H process,thread; D pid,tid; } PI;
IMPORT D __stdcall GetModuleFileNameW(H,W*,D);
IMPORT W *__stdcall GetCommandLineW(void);
IMPORT D __stdcall GetFileAttributesW(const W*);
IMPORT B __stdcall CreateProcessW(const W*,W*,void*,void*,B,D,void*,const W*,SI*,PI*);
IMPORT B __stdcall CloseHandle(H);
IMPORT void __stdcall ExitProcess(D);
IMPORT int __stdcall MessageBoxW(H,const W*,const W*,unsigned int);
static W root[32768],python[32768],command[32768];
static SI startup;
static PI child;
static int n;
static void error(const W *s){ MessageBoxW(0,s,L"Fizgig Advanced",0x10); ExitProcess(1); }
static void append(const W *s){while(*s){if(n>=32766)error(L"The launch command is too long.");command[n++]=*s++;}command[n]=0;}
void entry(void){
 D i=GetModuleFileNameW(0,root,32768); if(!i||i>=32768)error(L"Cannot locate the Fizgig installation.");
 while(i&&root[i-1]!='\\'&&root[i-1]!='/')--i; if(!i)error(L"Cannot locate the Fizgig installation.");
 root[i]=0;
 D j=0;while(root[j]){python[j]=root[j];j++;}
 const W *tail=L"venv\\Scripts\\pythonw.exe";while(*tail){if(j>=32766)error(L"Installation path too long.");python[j++]=*tail++;}python[j]=0;
 if(GetFileAttributesW(python)==0xffffffffUL)error(L"Fizgig's Python environment is missing. Run install_fizgig.bat (or the AMD installer) first.");
 append(L"\"");append(python);append(L"\" \"");append(root);append(L"launch_native.py\"");
 const W *p=GetCommandLineW(); if(*p=='\"'){++p;while(*p&&*p!='\"')++p;if(*p)++p;}else{while(*p&&*p!=' '&&*p!='\t')++p;}
 append(p); startup.cb=sizeof(startup);
 if(!CreateProcessW(python,command,0,0,0,0,0,root,&startup,&child))error(L"Could not start Fizgig. Check the Python installation.");
 CloseHandle(child.thread);CloseHandle(child.process);ExitProcess(0);
}
#else
#define _POSIX_C_SOURCE 200809L
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
int main(int argc,char **argv){
 char root[4096],python[4096],script[4096];
 ssize_t n=readlink("/proc/self/exe",root,sizeof(root)-1);
 if(n<=0||n>=(ssize_t)sizeof(root)-1){perror("Fizgig executable path");return 1;}
 root[n]=0;char *slash=strrchr(root,'/');if(!slash)return 1;*slash=0;
 if(snprintf(python,sizeof(python),"%s/venv/bin/python",root)>=(int)sizeof(python)||snprintf(script,sizeof(script),"%s/launch_native.py",root)>=(int)sizeof(script))return 1;
 if(access(python,X_OK)!=0){fputs("Fizgig's Python environment is missing. Run the installer first.\n",stderr);return 1;}
 if(chdir(root)){perror("Fizgig installation folder");return 1;}
 char **args=calloc((size_t)argc+2,sizeof(*args));if(!args)return 1;
 args[0]=python;args[1]=script;for(int i=1;i<argc;i++)args[i+1]=argv[i];
 execv(python,args);perror("Could not start Fizgig");return 1;
}
#endif
