<a href="./"><img src="../assets/ui/titlebar-skills.svg" width="100%" alt="skills.md: /system/skills.md"></a>

<sub><img src="../assets/ui/folder-system.svg" width="12" alt=""> <a href="../README.md">/</a> › <a href="./">system</a> › <b>skills.md</b></sub>

### `$ labib-pkg list --installed`

No proficiency bars here: each package lists **where it has been used**, so you can go and check.

<!--
How to add a skill: add a row to the right table. Put the project or course that proves it in the "used in" column.
Rows marked TBD are slots for things you use but that aren't public yet (e.g. C++ for competitive programming, Python for ML).
-->

#### Languages

| package | used in |
|---|---|
| `c` | Bare-metal AVR firmware: PWM motor control, ultrasonic ranging, I²C LCD driver ([rescue-bot](../apps/projects/rescue-bot.md)) |
| `html` `css` `javascript` | Personal web projects |
| <kbd>TBD</kbd> | e.g. C++ for competitive programming, Python for ML |

#### Frameworks & libraries

| package | used in |
|---|---|
| `tflite-micro` | On-device triage vision model ([rescue-bot](../apps/projects/rescue-bot.md)) |
| <kbd>TBD</kbd> | Web frameworks used in [PitLane](../apps/projects/pitlane.md) and [Dheu](../apps/projects/dheu.md) |

#### Databases

| package | used in |
|---|---|
| <kbd>TBD</kbd> | |

#### Machine learning & AI

| package | used in |
|---|---|
| `tinyml` | Training and deploying an image classifier on an ESP32-CAM ([rescue-bot](../apps/projects/rescue-bot.md)) |
| <kbd>TBD</kbd> | e.g. PyTorch, TensorFlow, scikit-learn |

#### Embedded & hardware

| package | used in |
|---|---|
| `atmega32a` | GPIO, ADC, timers/PWM, external interrupts, I²C (TWI), UART ([rescue-bot](../apps/projects/rescue-bot.md)) |
| `esp32-cam` | Camera capture and inference ([rescue-bot](../apps/projects/rescue-bot.md)) |
| `sensors` | QTR-8A IR array, TCS3200 colour, HC-SR04 ultrasonic, HC-05 Bluetooth, 24C256 EEPROM |

#### Developer tools

| package | used in |
|---|---|
| `git` | Everything in this filesystem |
| `avr-gcc` `avrdude` `usbasp` | Building and flashing ATmega32A firmware |
| `atmel-studio` `vscode` | AVR development |
| `arduino-ide` `esp-idf` | ESP32-CAM firmware |
| `make` | Reproducible firmware builds |

#### Other areas

| area | see |
|---|---|
| Algorithms & competitive programming | [interests.md](../home/farhan/interests.md) |
| Cybersecurity | [research](../apps/research/) |
| Full-stack development | [projects](../apps/projects/) |

<img src="../assets/ui/window-bottom.svg" width="100%" alt="">

<sub><a href="../README.md">⌂ Desktop</a> · <a href="./">↑ /system</a> · <a href="education.md">education.md →</a></sub>
