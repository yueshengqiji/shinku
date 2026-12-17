# C4-6：OneBot/NapCat 消息适配边界

## 目的

把 C4-4 的统一出站消息和 C4-1 的入站事件接到 OneBot/NapCat 的消息形状，验证
群聊、私聊、引用、文本和图片最终如何组成 action。网络客户端、WebSocket、token
和端口管理仍然属于外层宿主。

## 契约

- 入站接受 `post_type=message`，以及明确支持的 `notice/notify` 戳一戳事件，再交给
  `IncomingMessage.from_event()`；其他 notice 不得伪装成聊天消息；
- 群聊出站使用 `send_group_msg` + `group_id`；
- 私聊出站使用 `send_private_msg` + `user_id`；
- 引用、文本和图片保持同一个 `message` segment 列表；
- OneBot 错误统一转换为 `DeliveryResult` 的 rejected 状态；
- `NapCatActionTransport` 只调用注入的 `action_call`，不自己建立网络连接。
- 戳一戳只保留为瞬时 `event_kind=poke`，由路由判断 `target_id` 是否为当前机器人，
  不进入普通聊天记忆。
- 已确认戳到机器人的群内事件可以读取入站时已有的同群发言。默认取最近五分钟内
  最多八条，按接收顺序保留发言人，供本轮判断是否接话。没有近期发言时直接回应
  戳戳。私聊戳戳不附带群发言，戳戳本身也不会进入群发言快照。

## 灰度口径

本批使用内存 action caller 和假 OneBot 事件，验证 payload 形状和错误转换。没有连接
真实 NapCat、QQ 账号、WebSocket 或 HTTP 端口。
