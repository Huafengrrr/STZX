# 声途智行 STZX

声途智行是一套面向视障用户及其亲友的辅助出行系统。Android 主端连接 USB 双目摄像头，在手机上处理画面并提供语音提示。亲友端提供授权绑定、位置和轨迹查看等协同功能，uniCloud 提供鉴权、位置、告警和场景问答接口。

本项目获得大学生计算机设计大赛广东省二等奖、全国三等奖，目前持续迭代。

## 功能与进度

| 功能 | 当前状态 |
| --- | --- |
| 本地环境感知 | 主端接入 TFLite 目标检测、OpenCV 双目测距和 Android 语音播报。实际效果受模型、镜头与标定影响。 |
| 主动场景问答 | 通过云函数向配置的视觉模型提交单帧和问题。依赖网络及有效服务配置。 |
| 亲友协同 | 已有登录、绑定、位置、轨迹和告警相关实现。告警送达和异常恢复仍需端到端验收。 |
| 模型迭代 | 正在采集真实视角样本和验证新模型。本次运行资源为 `app/src/main/assets/yolo.tflite`。 |

本项目处于工程验证阶段。语音提示用于辅助理解环境，行走和过街仍需依靠白杖、定向行走训练及现场判断。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [app](./app) | Android 主端，包含相机接入、目标检测、测距及语音操作 |
| [STZX_Family](./STZX_Family) | 可单独打开的 Android 亲友端 |
| [stzx-unicloud](./stzx-unicloud) | 当前 uniCloud 支付宝云源码与数据库结构 |
| [docs/product](./docs/product) | 产品分析、PRD 和 AI 产品文档 |

## 产品文档

| 文档 | 内容 |
| --- | --- |
| [产品分析](./docs/product/声途智行_产品分析_V1.0.docx) | 用户任务、产品定位、现状和迭代取舍 |
| [产品需求文档](./docs/product/声途智行_PRD产品需求文档_V1.0.docx) | 功能规格、异常流程和验收用例 |
| [AI 需求说明书](./docs/product/声途智行_AI需求说明书_V1.0.docx) | 本地感知、语音调度、主动问答和降级规则 |
| [模型能力匹配矩阵](./docs/product/声途智行_模型能力匹配矩阵_V1.0.docx) | 任务与模型匹配、适用条件和对照测试 |
| [AI 评估指标体系](./docs/product/声途智行_AI评估指标体系_V1.0.docx) | 统计口径、建议门槛和发布阻断条件 |

## 本地运行

1. 安装 Git LFS 后执行以下命令获取主端代码及模型文件。

   ```bash
   git lfs install
   git clone https://github.com/Huafengrrr/STZX.git
   cd STZX
   git lfs pull
   ```

2. 用 Android Studio 打开仓库根目录运行主端，或打开 `STZX_Family` 单独运行亲友端。主端完整测试需要支持 USB OTG 的 ARM64 Android 手机和兼容双目摄像头。Android SDK 组件以各自的 `app/build.gradle.kts` 为准。
3. 云端部署见 [uniCloud 部署说明](./stzx-unicloud/README.md)。将自己的云函数地址通过 `STZX_API_URL` 传入两个 Android 项目。使用高德导航或地图时在本机构建配置中设置 `AMAP_WEB_KEY`，亲友端地图 SDK 还需 `AMAP_ANDROID_KEY`。Android 地图密钥应与应用包名和签名绑定。
4. 以下 PowerShell 示例在需要构建的 Android 项目目录下执行。密钥可放在本机用户级 Gradle 配置中。部署侧的 `DEEPSEEK_API_KEY` 和 `STZX_AUTH_SECRET` 通过云函数环境变量配置。

   ```powershell
   .\gradlew.bat assembleDebug -PSTZX_API_URL=https://your-domain.example/stzx-api
   ```

云函数目录下可以执行 `npm test` 运行本地自检。真机实测应覆盖相机断开、离线提示、语音打断和求助回执。
