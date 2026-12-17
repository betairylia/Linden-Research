# 接入一种新布局方法

在 `planners/` 下新建模块，把它注册到 `run.py` 的 MODELS。接口是 `plan(site, program, seed) -> Layout`。以 `python -m planners.growth_bench` 的 inspect_layout 为基本检查，增加方法时也要更新图鉴的显示名称和测试矩阵。

## 场地

体素坐标采用 xyz，Z 朝上，数组范围 0 到 255。初始俯视角从负 Y 看过来，房间中心可以使用浮点位置。场地由 `environment.make_site(kind, seed, co=False)` 构造。

- kind 可选 tree、cliff、flower、cave。co 模式以 tree 为基础。
- lift 是货梯中心 (128,31)，平台半径约 13。z 是上层通行地板高度 94。
- anchors 提供一组可选支点。stems 的每一项记录中心 x、y、名义半径与 256×256 的实际横截面。mask 是截面并集。规划先用这层轮廓，后续立体生长还会增加枝叶和岩台。
- field 是横截面障碍和边界的距离变换。clear(x,y) 在取整的体素位置查询。保留至少 r+4 的距离，房心离货梯至少 r+21，两房间距至少 r1+r2+9。建议用超椭圆的外接半径做更保守的检查。

## 玩法

见 [schema.py](schema.py)。Program.tasks 有四个必需工位，第一项接待入口。Program.pairs 表示必须同室的配对。Program.relations 每项为两个工位与往返权重。其他节点可选 barrel、flowers、chest，每间至多附加一种。rush 使用 smith 的所有素材和工位，只把锻炉到铁砧的权重改变。

## 输出

- Layout.pods 是 2 至 4 个 Pod，参数为 x、y、半径 r、工位名元组 tasks、屋顶 roof、下部装饰层数 rise、超椭圆指数 p、屋尖水平偏移 lean。r 为 19 到 31 的整数。1、2、3 件家具的最小半径分别为 19、22、26。rise 在 0 到 2 之间，每层 24 格，p 在 2 至 3.6 之间，lean 向量长度不超过 8。
- 屋顶可选 bell、petal、spire、hood。花丛在组装时统一使用花瓣截面。JSON 记录的是规划器请求的屋顶。
- Layout.edges 是互不重复的无向连接，-1 代表升降机，其余为房间索引。所有房间都必须从货梯可达。优先选择短桥，避免贯穿第三间房。组装时检查净空，必要时改道。
- Layout.notes 保存 JSON 诊断数据。可选 buds 每项为房间编号与一对水平单位向量分量，表示从墙脚伸出的托叶。
- 规划器只用本地随机源。场地、美术和规划各自使用独立输入。更改规则可能改变后续随机数消耗顺序。
