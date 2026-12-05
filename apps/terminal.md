<a href="./"><img src="../assets/ui/titlebar-terminal.svg" width="100%" alt="Terminal: guest@labibos"></a>

<sub><img src="../assets/ui/folder-apps.svg" width="12" alt=""> <a href="../README.md">/</a> › <a href="./">apps</a> › <b>terminal.md</b></sub>

<sub>A recorded session. GitHub can't run commands, but every path in the output is a working link.</sub>

<pre>
LabibOS 1.0 "Undercut" (tty1)
Last login: just now, from somewhere on the internet

<b>guest@labibos</b>:~$ whoami
farhan labib

<b>guest@labibos</b>:~$ uname -a
LabibOS labibos 1.0-undercut #2023 BUET-CSE x86_64 GNU/Curiosity

<b>guest@labibos</b>:~$ cat <a href="../home/farhan/about.md">~/about.md</a> | head -n 3
Computer science undergraduate, Department of CSE, BUET (2023 to present).
Into algorithms, machine learning, AI research, cybersecurity and full-stack work.
Off duty: F1 race weekends, games, anime.

<b>guest@labibos</b>:~$ ps -u farhan
  PID  STAT  COMMAND
  361  ?     <a href="projects/dheu.md">dheu</a>          ocean monitoring and ocean-health analytics
 1950  ?     <a href="projects/pitlane.md">pitlane</a>       F1-focused web application
  316  ?     <a href="projects/rescue-bot.md">rescue-bot</a>    autonomous disaster-rescue robot (CSE 316)

<b>guest@labibos</b>:~$ ls -l /system
-rw-r--r--  farhan  <a href="../system/skills.md">skills.md</a>            installed packages
-rw-r--r--  farhan  <a href="../system/education.md">education.md</a>         B.Sc. in CSE, BUET
-rw-r--r--  farhan  <a href="../system/experience.md">experience.md</a>        teams, roles, responsibilities
-rw-r--r--  farhan  <a href="../system/achievements.md">achievements.md</a>      awards and milestones
-rw-r--r--  farhan  <a href="../system/certifications.md">certifications.md</a>    courses and certificates

<b>guest@labibos</b>:~$ open <a href="projects/">/apps/projects/</a>
Launching Project Explorer... done.

<b>guest@labibos</b>:~$ history | tail -n 3
  2023  boot: kernel loaded at BUET CSE
  2026  build: rescue-bot (CSE 316): ATmega32A + ESP32-CAM
  2026  release: LabibOS 1.0 "Undercut"
        full log: <a href="../var/log/changelog.md">/var/log/changelog.md</a>

<b>guest@labibos</b>:~$ cat <a href="../etc/os-release">/etc/os-release</a> | grep PRETTY
PRETTY_NAME="LabibOS 1.0 (Undercut)"

<b>guest@labibos</b>:~$ sudo hire farhan
[sudo] password for guest: ********
guest is not in the sudoers file. Try the polite route instead:
  -> <a href="../etc/contact.md">/etc/contact.md</a>

<b>guest@labibos</b>:~$ exit
logout
</pre>

<img src="../assets/ui/window-bottom.svg" width="100%" alt="">

<sub><a href="../README.md">⌂ Desktop</a> · <a href="./">↑ /apps</a> · <a href="system-monitor.md">System Monitor →</a></sub>
