<a href="./"><img src="../../assets/ui/titlebar-rescue-bot.svg" width="100%" alt="rescue-bot.md: /apps/projects/rescue-bot.md"></a>

<sub><img src="../../assets/ui/folder-apps.svg" width="12" alt=""> <a href="../../README.md">/</a> › <a href="../">apps</a> › <a href="./">projects</a> › <b>rescue-bot.md</b></sub>

## Autonomous Disaster Rescue Robot

A line-following robot that explores an unknown, maze-like disaster zone. It reroutes around
blockages, slows down on damaged roads, builds a persistent map as it goes, and at the
destination uses an on-device vision model to triage the victim it finds.

Built for **CSE 316: Microcontroller & Embedded Systems Lab, BUET**, by a three-person team.

#### Get Info

| property | value |
|---|---|
| **Kind** | Embedded systems / robotics |
| **Process** | `PID 316` (the course code) |
| **Status** | <kbd>TBD</kbd> |
| **Role** | **AI & Communications**: ESP32-CAM setup and camera integration; training and deploying the triage vision model; the UART handshake protocol between controllers; Bluetooth telemetry and logging |
| **Stack** | C (avr-gcc), ATmega32A, ESP32-CAM, TensorFlow Lite for Microcontrollers |
| **Repository** | [github.com/Lebu-2k/Line-Follower-](https://github.com/Lebu-2k/Line-Follower-): project proposal and firmware tests (motor PWM, HC-SR04 ultrasonic, I²C LCD) |

#### How it works

```mermaid
flowchart LR
    subgraph sense [Sensing]
        QTR[QTR-8A IR array<br/>line width + position]
        TCS[TCS3200<br/>road-damage colour]
        US[HC-SR04<br/>obstacle distance]
    end
    MCU{{ATmega32A<br/>DFS exploration<br/>sensor fusion}}
    QTR -- ADC --> MCU
    TCS --> MCU
    US -- interrupt --> MCU
    MCU -- PWM --> DRV[L298N + N20 motors]
    MCU -- I²C --> EE[(24C256 EEPROM<br/>digital map)]
    MCU -- UART, time-multiplexed --> BT[HC-05<br/>Bluetooth telemetry]
    MCU -- UART trigger --> CAM[ESP32-CAM<br/>TFLite Micro triage]
```

| stage | what happens |
|---|---|
| **Explore** | DFS with backtracking through an unknown maze; visited nodes tracked in EEPROM |
| **Sense & classify** | Line width chooses the wider path; line colour (green / yellow / red) sets a speed tier |
| **Recover** | Obstacle detected → wait 3 s → reroute if still blocked |
| **Map** | Segments, road quality and blocked flags persisted to an I²C EEPROM |
| **Triage** | At the destination the ESP32-CAM classifies victim severity (critical / moderate / stable) and reports back over UART |
| **Log** | The full run streamed over Bluetooth |

#### Engineering notes

- **Why two controllers:** the ATmega32A has 2 KB of RAM and no camera interface, far too little for image buffering or inference. So the AVR does all real-time control, and the ESP32-CAM wakes only for triage.
- **One UART, two peers:** HC-05 and ESP32-CAM share the AVR's single hardware UART, time-multiplexed by phase (a software UART on a spare pin is the fallback).
- **Next:** BFS for the optimal return path over the stored map; a Wi-Fi live dashboard; multi-robot map sharing.

<img src="../../assets/ui/window-bottom.svg" width="100%" alt="">

<sub><a href="../../README.md">⌂ Desktop</a> · <a href="./">↑ Project Explorer</a> · <a href="pitlane.md">← pitlane.md</a></sub>
