# 项目教程

## animeBrainV1训练
```bash
# 创建训练文件夹
cd ../animeBrain
mkdir dataset/train
mkdir dataset/val
mkdir dataset/test

mkdir dataset/train/sakurajima_mai
mkdir dataset/train/makinohara_shoko
mkdir dataset/val/sakurajima_mai
mkdir dataset/val/makinohara_shoko
```

## Galaxy S9+刷ROOT

[参考教程](https://www.impdx.vip/archives/guo-xing-s9-sm-g9650-shua-ru-twrp-mgasik)

版本选择:

|项目|版本|
|:---|---:|
|官方ROM|SM-G9650 / CHC / G9650ZCS9FVA4 / Android 10 / Binary 9|
|TWRP|twrp-3.7.0_9-0-star2qltechn.img.tar|
|klabit87 Kernel|g9650_klabit_gsi_V6.5.zip|
|Multi-disabler|v3.1|
|Magisk|v26.1|

准备工作:
- 建议安装[ADB](https://developer.android.google.cn/tools/releases/platform-tools?hl=zh-cn)，将adb.exe的目录地址放到Path
- 下载安装驱动和刷机工具:[Odin3](https://odindownloader.com/),[Samsung Android USB Driver](https://developer.samsung.com/android-usb-driver)
- 准备[G9650 Binary 9官方ROM固件版本G9650ZCS9FVA4](https://samfw.com/firmware/SM-G9650/CHC/G9650ZCS9FVA4)、[Magisk](https://github.com/topjohnwu/Magisk/releases/tag/v26.1)、[TWRP for star2qltechn](https://dl.twrp.me/star2qltechn)、[klabit kernel](https://github.com/klabit87/android_kernel_samsung_sdm845/releases/tag/V6.5)、[Multidisabler-samsung](https://sourceforge.net/projects/eurekaroms/files/web_files/multidisabler-samsung-3.1.zip/download)

具体过程:
1. S9+开启OEM解锁，关机后，按住音量-、电源键、Bibxy按键开机，按音量+进入Download Mode模式
2. 电脑上下载好所需的文件后，将`Magisk-v26.1.apk`复制一份改名为`Magisk-v26.1.zip`用于刷机
3. 打开Odin3，检查左上角的COM口是否读取到，如果正常，点击AP，选中twrp，左侧配置关闭 **Auto Restart**，开始刷写。等待完成，左上角显示绿色PASS
4. 需要手速，音量-、电源键、Bibxy按键直到黑屏，然后立刻将音量-改成音量+进入TWRP模式