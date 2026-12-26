use clap::Parser;
use crossterm::event::{self, KeyCode};
use hdf5_pure::{DType, Dataset, File};
use ratatui::Frame;
use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Row, Table, TableState};

#[derive(Parser)]
struct Args {
    path: String,
}

struct AppState {
    file: File,
    dataset_names: Vec<String>,
    datasets: Vec<Dataset>,
}

impl AppState {
    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Self {
        let file = File::open_streaming(path).unwrap();
        let dataset_names = file
            .root()
            .datasets()
            .unwrap()
            .into_iter()
            .filter(|d| d != "pixels")
            .collect::<Vec<_>>();

        let datasets = dataset_names
            .iter()
            .map(|d| file.dataset(d).unwrap())
            .collect::<Vec<_>>();

        Self {
            file,
            dataset_names,
            datasets,
        }
    }
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();

    let mut table_state = TableState::default();
    table_state.select_first();
    table_state.select_first_column();

    let app_state = AppState::load(args.path);

    println!("{:?}", app_state.dataset_names);

    ratatui::run(|terminal| {
        loop {
            terminal.draw(|frame| render(frame, &mut table_state, &app_state))?;
            if let Some(key) = event::read()?.as_key_press_event() {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                    KeyCode::Char('j') | KeyCode::Down => table_state.select_next(),
                    KeyCode::Char('k') | KeyCode::Up => table_state.select_previous(),
                    KeyCode::Char('l') | KeyCode::Right => table_state.select_next_column(),
                    KeyCode::Char('h') | KeyCode::Left => table_state.select_previous_column(),
                    KeyCode::Char('g') => table_state.select_first(),
                    KeyCode::Char('G') => table_state.select_last(),
                    _ => {}
                }
            }
        }
    })
}

fn render(frame: &mut Frame, table_state: &mut TableState, app_state: &AppState) {
    let layout = Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).spacing(1);
    let [top, main] = frame.area().layout(&layout);

    let title = Line::from_iter([
        Span::from("Table Widget").bold(),
        Span::from(" (Press 'q' to quit and arrow keys to navigate)"),
    ]);
    frame.render_widget(title.centered(), top);

    render_table(frame, main, table_state, app_state);
}

/// Render a table with some rows and columns.
fn render_table(frame: &mut Frame, area: Rect, table_state: &mut TableState, app_state: &AppState) {
    const NUM_ENTRIES: usize = 128;

    let num_datasets = app_state.datasets.len();

    let header = app_state
        .dataset_names
        .iter()
        .zip(&app_state.datasets)
        .map(|(name, d)| {
            let shape = d.shape().unwrap();
            let dtype = d.dtype().unwrap();

            format!("{name} {dtype}{shape:?}")
        })
        .collect::<Vec<_>>();

    let header = Row::new(header).style(Style::new().bold()).bottom_margin(1);

    let grid = app_state
        .datasets
        .iter()
        .map(|d| read_hdf5_string(d, 0, NUM_ENTRIES).unwrap())
        .collect::<Vec<_>>();

    let rows = (0..NUM_ENTRIES)
        .map(|row| {
            let cells = (0..num_datasets)
                .map(|col| grid.get(col).unwrap().get(row).unwrap())
                .map(|e| Cell::new(e.clone()))
                .collect::<Vec<_>>();

            Row::new(cells)
        })
        .collect::<Vec<_>>();

    let widths: [Constraint; _] = [];
    let table = Table::new(rows, widths)
        .header(header)
        .column_spacing(2)
        .flex(Flex::Start)
        .style(Color::White)
        .row_highlight_style(Style::new().on_black().bold())
        .column_highlight_style(Color::Gray)
        .cell_highlight_style(Style::new().reversed().yellow());

    frame.render_stateful_widget(table, area, table_state);
}

fn read_hdf5_string(
    d: &Dataset,
    index: usize,
    count: usize,
) -> Result<Vec<String>, hdf5_pure::Error> {
    let (i, c) = (index as u64, count as u64);

    let shape = d.shape().unwrap();
    let dim = shape[1..].iter().fold(1, |acc, d| acc * d);

    let c = c * dim;

    let out = match d.dtype()? {
        DType::F32 => d
            .read_f32_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::F64 => d
            .read_f64_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::I8 => d
            .read_i8_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::I16 => d
            .read_i16_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::I32 => d
            .read_i32_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::I64 => d
            .read_i64_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::U8 => d
            .read_u8_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::U16 => d
            .read_u16_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::U32 => d
            .read_u32_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::U64 => d
            .read_u64_rows(i, c)?
            .into_iter()
            .map(|v| format!("{v}"))
            .collect(),
        DType::String => d.read_string_rows(i, c)?,
        DType::Compound(_items) => vec!["Coumpound".to_string(); count],
        DType::Enum(_items) => d.read_string_rows(i, c)?,
        DType::Array(_dtype, _items) => vec!["Array".to_string(); count],
        DType::VariableLengthString => d.read_string_rows(i, c)?,
        DType::ObjectReference => vec!["Object reference".to_string(); count],
        _ => vec!["Unknown".to_string(); count],
    };

    let out = out
        .windows(dim as usize)
        .map(|window| window.join(", "))
        .collect();

    Ok(out)
}
