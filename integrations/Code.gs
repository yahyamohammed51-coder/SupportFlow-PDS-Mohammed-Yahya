// Optional aggregate-only bridge. Set BRIDGE_SECRET, SHEET_ID, REPORT_EMAIL in Script Properties.
function doPost(e) {
  var p = PropertiesService.getScriptProperties();
  var d = JSON.parse(e.postData.contents);
  if (!p.getProperty('BRIDGE_SECRET') || d.key !== p.getProperty('BRIDGE_SECRET')) return ContentService.createTextOutput(JSON.stringify({ok:false}));
  var s = SpreadsheetApp.openById(p.getProperty('SHEET_ID'));
  var sheet = s.getSheetByName('Agent Ledger') || s.insertSheet('Agent Ledger');
  if (!sheet.getLastRow()) sheet.appendRow(['Timestamp Europe/Riga','Agent','Run Count']);
  var rows = (d.rows || []).filter(function(r){return /^EMP-0[1-8]/.test(r.employee) && Number.isInteger(r.runs) && r.runs>=0;});
  var t=Utilities.formatDate(new Date(),'Europe/Riga','yyyy-MM-dd HH:mm:ss');
  rows.forEach(function(r){sheet.appendRow([t,r.employee,r.runs]);});
  // Only the configured project report recipient receives aggregated counts.
  var recipient=p.getProperty('REPORT_EMAIL');
  if (recipient) MailApp.sendEmail(recipient,'SupportFlow daily summary',rows.map(function(r){return r.employee+': '+r.runs;}).join('\n') || 'No completed agent records.');
  return ContentService.createTextOutput(JSON.stringify({ok:true,status:'sent',rows:rows.length})).setMimeType(ContentService.MimeType.JSON);
}
