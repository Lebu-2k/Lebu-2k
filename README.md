<!--
  LabibOS 1.0 "Undercut" | the desktop.
  Every icon opens a real file or directory in this repository.
  Maintenance guide: tools/README.md
-->

<p align="center">
  <img src="assets/boot.svg" width="100%" alt="LabibOS 1.0 boot screen: Farhan Labib's personal operating system. Compiled at BUET CSE. Runs on algorithms, AI and F1.">
</p>

<p align="center">
  <a href="home/farhan/about.md"><img src="assets/icons/about.svg" width="104" alt="About Me"></a>
  <a href="apps/projects/"><img src="assets/icons/projects.svg" width="104" alt="Projects"></a>
  <a href="system/skills.md"><img src="assets/icons/skills.svg" width="104" alt="Skills"></a>
  <a href="system/experience.md"><img src="assets/icons/experience.svg" width="104" alt="Experience"></a>
  <a href="system/education.md"><img src="assets/icons/education.svg" width="104" alt="Education"></a>
  <a href="apps/research/"><img src="assets/icons/research.svg" width="104" alt="Research"></a>
  <br>
  <a href="system/achievements.md"><img src="assets/icons/achievements.svg" width="104" alt="Achievements"></a>
  <a href="system/certifications.md"><img src="assets/icons/certifications.svg" width="104" alt="Certifications"></a>
  <a href="home/farhan/interests.md"><img src="assets/icons/interests.svg" width="104" alt="Interests"></a>
  <a href="etc/contact.md"><img src="assets/icons/contact.svg" width="104" alt="Contact"></a>
  <a href="apps/terminal.md"><img src="assets/icons/terminal.svg" width="104" alt="Terminal"></a>
  <a href="apps/system-monitor.md"><img src="assets/icons/monitor.svg" width="104" alt="System Monitor"></a>
</p>

<p align="center"><sub>Folder colour = mount point&nbsp;&nbsp;·&nbsp;&nbsp;<img src="assets/ui/folder-home.svg" width="12" alt=""> /home&nbsp;&nbsp;<img src="assets/ui/folder-apps.svg" width="12" alt=""> /apps&nbsp;&nbsp;<img src="assets/ui/folder-system.svg" width="12" alt=""> /system&nbsp;&nbsp;<img src="assets/ui/folder-etc.svg" width="12" alt=""> /etc</sub></p>

<br>

<a href="home/farhan/"><img src="assets/ui/titlebar-status.svg" width="100%" alt="System Status: /proc/farhan/status"></a>

<table>
  <tr>
    <td><code>user</code></td><td><b>Farhan Labib</b></td>
    <td><code>host</code></td><td>Dept. of CSE, BUET</td>
  </tr>
  <tr>
    <td><code>role</code></td><td>Computer Science undergraduate</td>
    <td><code>uptime</code></td><td>since 2023</td>
  </tr>
  <tr>
    <td><code>focus</code></td><td>algorithms&nbsp;·&nbsp;ML/DL&nbsp;·&nbsp;AI research&nbsp;·&nbsp;cybersecurity&nbsp;·&nbsp;full-stack</td>
    <td><code>load</code></td><td>3 processes (see <a href="apps/projects/">top</a>)</td>
  </tr>
  <tr>
    <td><code>off-duty</code></td><td>F1 race weekends&nbsp;·&nbsp;gaming&nbsp;·&nbsp;anime</td>
    <td><code>status</code></td><td><img src="assets/ui/dot-online.svg" width="9" alt=""> online, accepting visitors</td>
  </tr>
</table>

<img src="assets/ui/window-bottom.svg" width="100%" alt="">

<br>

<a href="apps/terminal.md"><img src="assets/ui/titlebar-terminal.svg" width="100%" alt="Terminal: guest@labibos"></a>

<pre>
<b>guest@labibos</b>:~$ whoami
farhan labib: CS undergrad at BUET, building where algorithms, AI and the web meet.

<b>guest@labibos</b>:~$ neofetch
   .-----.              <b>farhan</b>@<b>labibos</b>
   |     |              --------------
   |     |              <b>OS</b>        LabibOS 1.0 "Undercut"
   |     |              <b>Host</b>      Dept. of CSE, BUET
   |     |              <b>Uptime</b>    since 2023
   |     '--------.     <b>Shell</b>     curiosity
   |   ~^~   ~^~  |     <b>Focus</b>     algorithms · ML/DL · security · web
   '--------------'     <b>Running</b>   <a href="apps/projects/dheu.md">dheu</a> · <a href="apps/projects/pitlane.md">pitlane</a> · <a href="apps/projects/rescue-bot.md">rescue-bot</a>
    L A B I B O S       <b>Off-duty</b>  F1 · games · anime
                        <b>Contact</b>   <a href="etc/contact.md">/etc/contact.md</a>

<b>guest@labibos</b>:~$ ls -F /home/farhan /apps /system /etc /var/log
<b>/home/farhan:</b>  <a href="home/farhan/about.md">about.md</a>  <a href="home/farhan/interests.md">interests.md</a>
<b>/apps:</b>         <a href="apps/projects/">projects/</a>  <a href="apps/research/">research/</a>  <a href="apps/terminal.md">terminal.md</a>  <a href="apps/system-monitor.md">system-monitor.md</a>
<b>/system:</b>       <a href="system/skills.md">skills.md</a>  <a href="system/education.md">education.md</a>  <a href="system/experience.md">experience.md</a>
               <a href="system/achievements.md">achievements.md</a>  <a href="system/certifications.md">certifications.md</a>
<b>/etc:</b>          <a href="etc/contact.md">contact.md</a>  <a href="etc/os-release">os-release</a>
<b>/var/log:</b>      <a href="var/log/changelog.md">changelog.md</a>

<b>guest@labibos</b>:~$ ▌
</pre>

<img src="assets/ui/window-bottom.svg" width="100%" alt="">

<br>

<a href="apps/projects/"><img src="assets/ui/titlebar-processes.svg" width="100%" alt="Processes: top -u farhan"></a>

| PID | PROCESS | STATE | DESCRIPTION | OPEN |
|---:|---|:---:|---|---|
| `361` | **dheu** | <kbd>TBD</kbd> | Ocean monitoring and ocean-health analytics (Dheu / SARgonauts) | [`dheu.md`](apps/projects/dheu.md) |
| `1950` | **pitlane** | <kbd>TBD</kbd> | An F1-focused web application | [`pitlane.md`](apps/projects/pitlane.md) |
| `316` | **rescue-bot** | <kbd>TBD</kbd> | Autonomous disaster-rescue robot: ATmega32A + ESP32-CAM, on-device triage AI (CSE 316) | [`rescue-bot.md`](apps/projects/rescue-bot.md) |

<sub>The PIDs are easter eggs: 361 million km² of ocean, Formula 1's first season, and a course code.</sub>

<img src="assets/ui/window-bottom.svg" width="100%" alt="">

<br>

<a href="apps/system-monitor.md"><img src="assets/ui/titlebar-monitor.svg" width="100%" alt="System Monitor: github.com/Lebu-2k"></a>

<img src="assets/generated/system-monitor.svg" width="100%" alt="System Monitor: public GitHub activity for Lebu-2k (contributions, streaks, repositories, languages). Text version in apps/system-monitor.md">

<img src="assets/ui/window-bottom.svg" width="100%" alt="">

<br>

<p align="center">
  <a href="etc/os-release"><img src="assets/dock/start.svg" height="40" alt="LabibOS: about this system"></a>
  <a href="https://github.com/Lebu-2k"><img src="assets/dock/desktop.svg" height="40" alt="Desktop"></a>
  <a href="apps/projects/"><img src="assets/dock/projects.svg" height="40" alt="Projects"></a>
  <a href="apps/terminal.md"><img src="assets/dock/terminal.svg" height="40" alt="Terminal"></a>
  <a href="apps/system-monitor.md"><img src="assets/dock/monitor.svg" height="40" alt="Monitor"></a>
  <a href="var/log/changelog.md"><img src="assets/dock/changelog.svg" height="40" alt="Changelog"></a>
  <a href="https://github.com/Lebu-2k?tab=repositories"><img src="assets/dock/github.svg" height="40" alt="GitHub repositories"></a>
  <a href="etc/contact.md"><img src="assets/dock/contact.svg" height="40" alt="Contact"></a>
  <img src="assets/dock/tray.svg" height="40" alt="online, uptime since 2023">
</p>

<p align="center">
  <img src="assets/footer.svg" width="100%" alt="guest@labibos:~$ exit. Session saved. Thanks for exploring LabibOS; see you on the next lap.">
</p>
