# 桌面发布签名

正式安装包从 `release` 分支运行 **Desktop installers**，勾选 `publish`。工作流先检查签名配置，再构建安装包。发布作业在 Windows 签名和 macOS 公证验证通过后生成校验文件并创建版本标签。日常验证构建可使用默认的 `publish=false`。

在仓库 **Settings → Environments → desktop-signing** 中配置凭据。该环境的部署分支规则为 `release`，发布分支由受信任的维护者管理。

## macOS

使用带私钥的 Developer ID Application 证书，以及支持 `notarytool` 的 App Store Connect 团队 API 密钥。[Apple 签名和公证要求](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)

| 环境配置 | 类型 | 值 |
| --- | --- | --- |
| `APPLE_DEVELOPER_ID_P12_BASE64` | Secret | 证书和私钥导出的加密 `.p12` 文件，经 Base64 编码 |
| `APPLE_DEVELOPER_ID_P12_PASSWORD` | Secret | `.p12` 文件口令 |
| `APPLE_NOTARY_KEY_BASE64` | Secret | 团队 API 密钥 `.p8` 文件，经 Base64 编码 |
| `APPLE_NOTARY_KEY_ID` | Variable | 团队 API 密钥 ID |
| `APPLE_NOTARY_ISSUER_ID` | Variable | App Store Connect 团队的 Issuer ID |

可以用管道从本地录入文件，避免把私钥内容写进仓库或终端历史。

```bash
base64 < developer-id.p12 | tr -d '\n' | gh secret set APPLE_DEVELOPER_ID_P12_BASE64 --env desktop-signing
base64 < AuthKey.p8 | tr -d '\n' | gh secret set APPLE_NOTARY_KEY_BASE64 --env desktop-signing
gh secret set APPLE_DEVELOPER_ID_P12_PASSWORD --env desktop-signing
```

## Windows

默认使用 Azure Artifact Signing 的 Public Trust 证书配置。为 Entra 应用配置 GitHub OIDC 联合凭据，并在目标证书配置上授予签名角色。[Azure 账户与地区要求](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart) · [GitHub 到 Azure 的 OIDC 配置](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure)

- Issuer 使用 `https://token.actions.githubusercontent.com`，Audience 使用 `api://AzureADTokenExchange`。
- 当前仓库的默认 Subject 为 `repo:susbc/Machine_Learning_Project:environment:desktop-signing`。仓库启用不可变 OIDC 主题后，以 GitHub 实际主题为准。
- 在 `desktop-signing` 环境添加 Variables `AZURE_CLIENT_ID`、`AZURE_TENANT_ID`、`AZURE_SIGNING_ENDPOINT`、`AZURE_SIGNING_ACCOUNT`、`AZURE_SIGNING_PROFILE`。

使用其他公开信任 CA 的 Authenticode 证书时，将仓库 Variable `WINDOWS_SIGNING_PROVIDER` 设为 `store`，在 `desktop-signing` 环境设置 `WINDOWS_SIGNER_THUMBPRINT`。发布使用带 `desktop-signing` 标签的专用 Windows x64 自托管 runner。runner 服务账号的 `Cert:\CurrentUser\My` 中需安装由 HSM 或密钥存储提供程序支持非交互访问的签名证书，并准备 Windows SDK SignTool 和 NSIS。可用环境 Variable `WINDOWS_SIGNING_TIMESTAMP_URL` 指定 RFC 3161 时间戳服务。
