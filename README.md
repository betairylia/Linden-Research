# Linden　夜钟节

[**进入夜钟节**](https://betairylia.github.io/Linden-Research/Linden/Nightfall.html)　·　[阅读图文报告](https://betairylia.github.io/Linden-Research/Linden/Report.html)　·　[试着移动货物](https://betairylia.github.io/Linden-Research/Linden/Freight.html)　·　[浏览 144 座工坊](https://betairylia.github.io/Linden-Research/Sylva/)

一片树冠能托住多大的市集？从一份给铁匠的订单开始，沿着地板、屋檐和树枝，试着让整座城市从玩家要做的事里长出来。

[图文研究报告](Linden/README.md)　·　[夜钟节的街道](Linden/notes/city.md)　·　[把树冠长成字](Linden/notes/condition.md)　·　[重物与支点](Linden/notes/constellation.md)　·　[最初的三种规划法](Sylva/README.md)

![002 号六岛树冠城](Linden/plates/city/promenade/002/0.jpg)

## 走进树冠城

在船埠按 **E** 领委托。用 **WASD** 走路，鼠标环顾，**M** 打开地图，**G** 自动带路。**V** 俯瞰全城，**Esc** 可以换种子。六座城有独立进度，途中可以收集票印。敲响夜钟时，你选的曲谱和打铁节奏都会回来。

[002 桐花港](https://betairylia.github.io/Linden-Research/Linden/Nightfall.html?seed=002)　·　[006 千灯岭](https://betairylia.github.io/Linden-Research/Linden/Nightfall.html?seed=006)　·　[211 双栈岛](https://betairylia.github.io/Linden-Research/Linden/Nightfall.html?seed=211)　·　[操作与重建](Linden/stroll/README.md)

下载仓库后在 `Linden` 目录执行 `python -m studies.offline`，然后双击 `Nightfall.html`。只看报告可以直接打开 `Linden/Report.html`。浏览器演示需要 WebGL 2 和 DecompressionStream。

## 从哪里读起

- [Linden](Linden) 从用途与连接关系出发，沿曲线构造建筑、树木、藤蔓、岩岸与交通。研究记录了形状对照、失败的样本、自动调整和实际落脚点检查。
- [Sylva](Sylva) 从房间和工位开始。只改变铁匠往返锻炉和铁砧的频率，看同一棵树上的工坊怎么重排。
- [研究短片《解缆》](Linden/plates/harbor/cast-off.mp4) 跟一个旅客搭升降机、取票、等船靠岸。
- [树冠城](Linden/notes/lagoon.md) 在六个种子里比较了树枝能否避开屋顶，玩家站在桥上又能否找到下一座地标。

两轮研究都用 Python 与 Rust，包含可重复运行的脚本、图规则、测量数据和图像。研究里的载荷与材料参数用于方案间的比较。地形与几何约束均为游戏原型。Tinkalune 游戏工程本身另行维护。

## 复现实验

使用 Windows、Python 3.13 与 Rust 工具链。在相应目录安装 `requirements.txt` 中的依赖。Linden 在首次运行时编译本机几何库，大场景需要充足的内存和磁盘空间。

```powershell
cd Linden
python -m pip install -r requirements.txt
python -m unittest discover -s tests
node studies/graph.mjs vespers
```

夜钟节的 512 份图及其语法已经归档。重做早期十种算法的基准白模需要最初的房屋生成档案。这里保留了比较图、统计与重绘脚本。
