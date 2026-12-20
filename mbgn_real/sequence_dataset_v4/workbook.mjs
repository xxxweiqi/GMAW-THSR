import fs from 'node:fs/promises'
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import path from 'node:path'
const runtime = process.argv[2]
const require = createRequire(path.join(runtime,'package.json'))
const {Workbook, SpreadsheetFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')))
const tables = JSON.parse(await fs.readFile('tables.json','utf8'))
const wb=Workbook.create()
for(const {name,title,headers,values,widths} of tables){
    const sh=wb.worksheets.add(name)
    sh.showGridLines=false
    const n=headers.length
    const r=(a,b,c,d)=>sh.getRangeByIndexes(a,b,c,d)
    r(1,1,1,1).values=[[title]]
    r(1,1,1,n).format.font={bold:true,color:'#193F57',size:15}
    r(1,1,1,n).format.rowHeight=28
    r(3,1,1,n).values=[headers]
    const h=r(3,1,1,n)
    h.format.fill='#1C4863'
    h.format.font={bold:true,color:'#FFFFFF',size:11}
    h.format.rowHeight=25
    h.format.horizontalAlignment='center'
    h.format.verticalAlignment='center'
    const body=r(4,1,values.length,n)
    body.values=values
    body.format.font={color:'#193F57',size:11}
    body.format.rowHeight=20
    for(let i=0;i<values.length;i+=2)r(4+i,1,1,n).format.fill='#E8F2F7'
    r(0,0,1,1).format.columnWidth=3
    widths.forEach((w,i)=>r(3,i+1,1,1).format.columnWidth=w)
    sh.freezePanes.freezeRows(4)
}
const image=await wb.render({sheetName:tables[0].name,range:'A1:J9',scale:1,format:'png'})
await fs.writeFile('workbook_preview.png',new Uint8Array(await image.arrayBuffer()))
const output=await SpreadsheetFile.exportXlsx(wb)
await output.save('dataset_summary.xlsx')
