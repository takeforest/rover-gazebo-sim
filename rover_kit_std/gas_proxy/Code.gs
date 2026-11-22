/**
 * ライトローバー講座：Claude API 中継（Google Apps Script）
 *
 * 目的：
 *   ・Anthropic の APIキーを受講者PCに置かない（キーはこのスクリプトのプロパティにだけ保存）
 *   ・チームごとの合言葉（トークン）で利用者を限定する
 *   ・チームごとに1日あたりの回数上限を設ける（使いすぎ防止）
 *
 * 設定（スクリプトエディタ →「プロジェクトの設定」→「スクリプト プロパティ」）：
 *   ANTHROPIC_API_KEY : Anthropic の APIキー
 *   TEAM_TOKENS       : チーム名:合言葉 をカンマ区切り  例) team01:sakura-41,team02:take-77
 *   MODEL             : 使うモデル名（省略時 claude-haiku-5-5）
 *   DAILY_LIMIT       : 1チーム1日あたりの上限回数（省略時 200）
 *
 * デプロイ：「デプロイ」→「新しいデプロイ」→ 種類「ウェブアプリ」
 *   次のユーザーとして実行：自分 ／ アクセスできるユーザー：全員
 *   表示された URL（…/exec）を各PCの course_config.yaml の proxy_url に貼る
 */

function doPost(e) {
  try {
    var body = JSON.parse(e.postData.contents);
    var props = PropertiesService.getScriptProperties();

    // 1) 合言葉の確認
    var team = String(body.team || '');
    var tokens = parseTokens_(props.getProperty('TEAM_TOKENS') || '');
    if (!team || tokens[team] !== String(body.token || '')) {
      return json_({ ok: false, error: '合言葉（proxy_token）またはチーム名が違います' });
    }

    // 2) 1日あたりの回数制限
    var limit = Number(props.getProperty('DAILY_LIMIT') || 200);
    var key = 'count_' + team + '_' + Utilities.formatDate(new Date(), 'Asia/Tokyo', 'yyyyMMdd');
    var cache = CacheService.getScriptCache();
    var count = Number(cache.get(key) || 0);
    if (count >= limit) {
      return json_({ ok: false, error: '本日の利用上限（' + limit + '回）に達しました' });
    }
    cache.put(key, String(count + 1), 21600);

    // 3) Claude API を呼ぶ
    var payload = {
      model: props.getProperty('MODEL') || 'claude-haiku-5-5',
      max_tokens: 400,
      system: String(body.system || ''),
      messages: [{ role: 'user', content: String(body.user || '') }]
    };
    var res = UrlFetchApp.fetch('https://api.anthropic.com/v1/messages', {
      method: 'post',
      contentType: 'application/json',
      headers: {
        'x-api-key': props.getProperty('ANTHROPIC_API_KEY'),
        'anthropic-version': '2023-06-01'
      },
      payload: JSON.stringify(payload),
      muteHttpExceptions: true
    });
    var code = res.getResponseCode();
    var data = JSON.parse(res.getContentText());
    if (code !== 200) {
      var msg = (data && data.error && data.error.message) ? data.error.message : ('HTTP ' + code);
      return json_({ ok: false, error: 'Claude API エラー: ' + msg });
    }
    var text = (data.content || [])
      .filter(function (c) { return c.type === 'text'; })
      .map(function (c) { return c.text; })
      .join('\n');
    return json_({ ok: true, text: text, used_today: count + 1 });
  } catch (err) {
    return json_({ ok: false, error: '中継の内部エラー: ' + err });
  }
}

/** 動作確認用：ブラウザで URL を開くと「中継は動いています」と表示される */
function doGet() {
  return json_({ ok: true, message: '中継は動いています' });
}

/** スクリプトエディタから実行して、APIキーとモデルが正しいか確認する */
function testClaude() {
  var props = PropertiesService.getScriptProperties();
  var tokens = parseTokens_(props.getProperty('TEAM_TOKENS') || '');
  var team = Object.keys(tokens)[0];
  var fake = { postData: { contents: JSON.stringify({
    team: team, token: tokens[team],
    system: '行き先の一覧: 会議室A、受付。JSONだけで答える: {"destinations": [...], "reply": "...", "question": ""}',
    user: '会議室Aに行って'
  }) } };
  Logger.log(doPost(fake).getContent());
}

function parseTokens_(s) {
  var out = {};
  s.split(',').forEach(function (pair) {
    var p = pair.trim().split(':');
    if (p.length === 2) out[p[0].trim()] = p[1].trim();
  });
  return out;
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
